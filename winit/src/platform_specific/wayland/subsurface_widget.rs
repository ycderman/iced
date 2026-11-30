// TODO z-order option?

use crate::core::{
    ContentFit, Element, Length, Rectangle, Size, Vector,
    layout::{self, Layout},
    mouse, renderer,
    widget::{self, Widget},
};
use std::{
    cell::RefCell,
    collections::HashMap,
    fmt::Debug,
    future::Future,
    hash::{Hash, Hasher},
    mem,
    os::unix::io::{AsFd, OwnedFd},
    pin::Pin,
    ptr,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU32, Ordering},
    },
    task,
};

use crate::futures::futures::channel::oneshot;
use cctk::sctk::{
    compositor::SurfaceData,
    error::GlobalError,
    globals::{GlobalData, ProvidesBoundGlobal},
    reexports::client::{
        Connection, Dispatch, Proxy, QueueHandle, WEnum, delegate_noop,
        protocol::{
            wl_buffer::{self, WlBuffer},
            wl_compositor::WlCompositor,
            wl_output,
            wl_shm::{self, WlShm},
            wl_shm_pool::{self, WlShmPool},
            wl_subcompositor::WlSubcompositor,
            wl_subsurface::WlSubsurface,
            wl_surface::WlSurface,
        },
    },
    shm::slot::SlotPool,
};
use iced_futures::core::window;
use wayland_protocols::wp::{
    alpha_modifier::v1::client::{
        wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1,
        wp_alpha_modifier_v1::WpAlphaModifierV1,
    },
    fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1,
    linux_dmabuf::zv1::client::{
        zwp_linux_buffer_params_v1::{self, ZwpLinuxBufferParamsV1},
        zwp_linux_dmabuf_v1::{self, ZwpLinuxDmabufV1},
    },
    presentation_time::client::{
        wp_presentation::{self, WpPresentation},
        wp_presentation_feedback::{self, WpPresentationFeedback},
    },
    viewporter::client::{
        wp_viewport::WpViewport, wp_viewporter::WpViewporter,
    },
};
use winit::window::WindowId;

use crate::platform_specific::{
    SurfaceIdWrapper, event_loop::state::SctkState,
};

#[derive(Debug)]
pub struct Plane {
    pub fd: OwnedFd,
    pub plane_idx: u32,
    pub offset: u32,
    pub stride: u32,
}

#[derive(Debug)]
pub struct Dmabuf {
    pub width: i32,
    pub height: i32,
    pub planes: Vec<Plane>,
    pub format: u32,
    pub modifier: u64,
}

#[derive(Debug)]
pub struct Shmbuf {
    pub fd: OwnedFd,
    pub offset: i32,
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: wl_shm::Format,
}

#[derive(Debug)]
pub enum BufferSource {
    Shm(Shmbuf),
    Dma(Dmabuf),
}

impl From<Shmbuf> for BufferSource {
    fn from(buf: Shmbuf) -> Self {
        Self::Shm(buf)
    }
}

impl From<Dmabuf> for BufferSource {
    fn from(buf: Dmabuf) -> Self {
        Self::Dma(buf)
    }
}

#[derive(Debug)]
struct SubsurfaceBufferInner {
    source: Arc<BufferSource>,
    _sender: oneshot::Sender<()>,
}

/// Refcounted type containing a `BufferSource` with a sender that is signaled
/// all references  are dropped and `wl_buffer`s created from the source are
/// released.
#[derive(Clone, Debug)]
pub struct SubsurfaceBuffer(Arc<SubsurfaceBufferInner>);

pub struct BufferData {
    source: WeakBufferSource,
    // This reference is held until the surface `release`s the buffer
    subsurface_buffer: Mutex<Option<SubsurfaceBuffer>>,
}

impl BufferData {
    fn for_buffer(buffer: &WlBuffer) -> Option<&Self> {
        buffer.data::<BufferData>()
    }
}

/// Future signalled when subsurface buffer is released
pub struct SubsurfaceBufferRelease(oneshot::Receiver<()>);

impl SubsurfaceBufferRelease {
    /// Non-blocking check if buffer is released yet, without awaiting
    pub fn released(&mut self) -> bool {
        self.0.try_recv() == Ok(None)
    }
}

impl Future for SubsurfaceBufferRelease {
    type Output = ();

    fn poll(
        mut self: Pin<&mut Self>,
        cx: &mut task::Context<'_>,
    ) -> task::Poll<()> {
        Pin::new(&mut self.0).poll(cx).map(|_| ())
    }
}

impl SubsurfaceBuffer {
    pub fn new(source: Arc<BufferSource>) -> (Self, SubsurfaceBufferRelease) {
        let (_sender, receiver) = oneshot::channel();
        let subsurface_buffer =
            SubsurfaceBuffer(Arc::new(SubsurfaceBufferInner {
                source,
                _sender,
            }));
        (subsurface_buffer, SubsurfaceBufferRelease(receiver))
    }

    pub fn width(&self) -> i32 {
        match &*self.0.source {
            BufferSource::Dma(dma) => dma.width,
            BufferSource::Shm(shm) => shm.width,
        }
    }

    pub fn height(&self) -> i32 {
        match &*self.0.source {
            BufferSource::Dma(dma) => dma.height,
            BufferSource::Shm(shm) => shm.height,
        }
    }

    // Behavior of `wl_buffer::released` is undefined if attached to multiple surfaces. To allow
    // things like that, create a new `wl_buffer` each time.
    fn create_buffer(
        &self,
        shm: &WlShm,
        dmabuf: Option<&ZwpLinuxDmabufV1>,
        qh: &QueueHandle<SctkState>,
    ) -> Option<WlBuffer> {
        // create reference to source, that is dropped on release
        match self.0.source.as_ref() {
            BufferSource::Shm(buf) => {
                let pool = shm.create_pool(
                    buf.fd.as_fd(),
                    buf.offset + buf.height * buf.stride,
                    qh,
                    GlobalData,
                );
                let buffer = pool.create_buffer(
                    buf.offset,
                    buf.width,
                    buf.height,
                    buf.stride,
                    buf.format,
                    qh,
                    BufferData {
                        source: WeakBufferSource(Arc::downgrade(
                            &self.0.source,
                        )),
                        subsurface_buffer: Mutex::new(Some(self.clone())),
                    },
                );
                pool.destroy();
                Some(buffer)
            }
            BufferSource::Dma(buf) => {
                if let Some(dmabuf) = dmabuf {
                    let params = dmabuf.create_params(qh, GlobalData);
                    for plane in &buf.planes {
                        let modifier_hi = (buf.modifier >> 32) as u32;
                        let modifier_lo = (buf.modifier & 0xffffffff) as u32;
                        params.add(
                            plane.fd.as_fd(),
                            plane.plane_idx,
                            plane.offset,
                            plane.stride,
                            modifier_hi,
                            modifier_lo,
                        );
                    }
                    // Will cause protocol error if format is not supported
                    Some(params.create_immed(
                        buf.width,
                        buf.height,
                        buf.format,
                        zwp_linux_buffer_params_v1::Flags::empty(),
                        qh,
                        BufferData {
                            source: WeakBufferSource(Arc::downgrade(
                                &self.0.source,
                            )),
                            subsurface_buffer: Mutex::new(Some(self.clone())),
                        },
                    ))
                } else {
                    None
                }
            }
        }
    }
}

impl PartialEq for SubsurfaceBuffer {
    fn eq(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.0, &rhs.0)
    }
}

impl Dispatch<WlShmPool, GlobalData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &WlShmPool,
        _: wl_shm_pool::Event,
        _: &GlobalData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
        unreachable!()
    }
}

impl Dispatch<ZwpLinuxDmabufV1, GlobalData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &ZwpLinuxDmabufV1,
        _: zwp_linux_dmabuf_v1::Event,
        _: &GlobalData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
    }
}

impl Dispatch<ZwpLinuxBufferParamsV1, GlobalData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &ZwpLinuxBufferParamsV1,
        _: zwp_linux_buffer_params_v1::Event,
        _: &GlobalData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
    }
}

impl Dispatch<WlBuffer, GlobalData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &WlBuffer,
        event: wl_buffer::Event,
        _: &GlobalData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
        match event {
            wl_buffer::Event::Release => {}
            _ => unreachable!(),
        }
    }
}

impl Dispatch<WlBuffer, BufferData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &WlBuffer,
        event: wl_buffer::Event,
        data: &BufferData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
        match event {
            wl_buffer::Event::Release => {
                // Release reference to `SubsurfaceBuffer`
                _ = data.subsurface_buffer.lock().unwrap().take();
            }
            _ => unreachable!(),
        }
    }
}

// Clock of `wp_presentation` timestamps (`clockid_t`); CLOCK_MONOTONIC until told.
static PRESENTATION_CLOCK: AtomicU32 = AtomicU32::new(1);

impl Dispatch<WpPresentation, GlobalData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &WpPresentation,
        event: wp_presentation::Event,
        _: &GlobalData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            PRESENTATION_CLOCK.store(clk_id, Ordering::Relaxed);
        }
    }
}

/// What the compositor reported about frames shown by a [`SubsurfacePresenter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentationTiming {
    /// When the last presented frame turned visible, in ns of `clock_id`.
    pub time_ns: u64,
    /// Output refresh duration in ns, 0 if unknown (e.g. variable refresh).
    pub refresh_ns: u32,
    /// Output vblank counter of that presentation, 0 if unknown.
    pub seq: u64,
    /// `wp_presentation_feedback.kind` flags of that presentation.
    pub flags: u32,
    /// `clockid_t` of `time_ns`.
    pub clock_id: u32,
    /// Frames reported as presented and as discarded since attaching.
    pub presented: u64,
    pub discarded: u64,
}

#[doc(hidden)]
pub struct FeedbackData(Arc<Mutex<PresentationTiming>>);

impl Dispatch<WpPresentationFeedback, FeedbackData> for SctkState {
    fn event(
        _: &mut SctkState,
        _: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        data: &FeedbackData,
        _: &Connection,
        _: &QueueHandle<SctkState>,
    ) {
        let mut t = data.0.lock().unwrap();
        match event {
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                seq_hi,
                seq_lo,
                flags,
            } => {
                let sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
                t.time_ns = sec * 1_000_000_000 + u64::from(tv_nsec);
                t.refresh_ns = refresh;
                t.seq = (u64::from(seq_hi) << 32) | u64::from(seq_lo);
                t.flags = match flags {
                    WEnum::Value(k) => k.bits(),
                    WEnum::Unknown(v) => v,
                };
                t.clock_id = PRESENTATION_CLOCK.load(Ordering::Relaxed);
                t.presented += 1;
            }
            wp_presentation_feedback::Event::Discarded => t.discarded += 1,
            _ => {}
        }
    }
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub(crate) struct WeakBufferSource(Weak<BufferSource>);

impl PartialEq for WeakBufferSource {
    fn eq(&self, rhs: &Self) -> bool {
        Weak::ptr_eq(&self.0, &rhs.0)
    }
}

impl Eq for WeakBufferSource {}

impl Hash for WeakBufferSource {
    fn hash<H: Hasher>(&self, state: &mut H) {
        ptr::hash::<BufferSource, _>(self.0.as_ptr(), state)
    }
}

// Implement `ProvidesBoundGlobal` to use `SlotPool`
struct ShmGlobal<'a>(&'a WlShm);

impl<'a> ProvidesBoundGlobal<WlShm, 1> for ShmGlobal<'a> {
    fn bound_global(&self) -> Result<WlShm, GlobalError> {
        Ok(self.0.clone())
    }
}

/// Shows buffers on a [`Subsurface`] directly from any thread, without waiting
/// for the parent window to redraw.
///
/// Give the same presenter to [`Subsurface::presenter`]. Once that subsurface
/// is mapped it is switched to desynchronized mode and [`present`] attaches and
/// commits each buffer immediately, so the compositor shows it at the next
/// refresh on its own timing (e.g. video frames). Buffers given to the widget
/// are then only used until the first `present`.
///
/// [`present`]: SubsurfacePresenter::present
#[derive(Clone, Default)]
pub struct SubsurfacePresenter(Arc<Mutex<PresenterInner>>);

#[derive(Default)]
struct PresenterInner {
    target: Option<PresenterTarget>,
    presented: bool,
    timing: Arc<Mutex<PresentationTiming>>,
}

struct PresenterTarget {
    surface: WlSurface,
    shm: WlShm,
    dmabuf: Option<ZwpLinuxDmabufV1>,
    presentation: Option<WpPresentation>,
    qh: QueueHandle<SctkState>,
    // `wl_buffer`s created for each source, reused once released.
    buffers: HashMap<WeakBufferSource, Vec<WlBuffer>>,
}

impl PresenterTarget {
    fn wl_buffer(&mut self, buffer: &SubsurfaceBuffer) -> Option<WlBuffer> {
        // Forget `wl_buffer`s of sources the client dropped (e.g. on resize).
        self.buffers.retain(|source, wl_buffers| {
            let alive = source.0.strong_count() > 0;
            if !alive {
                wl_buffers.iter().for_each(|b| b.destroy());
            }
            alive
        });
        let key = WeakBufferSource(Arc::downgrade(&buffer.0.source));
        let cached = self.buffers.entry(key).or_default();
        for wl_buffer in cached.iter() {
            let mut held = BufferData::for_buffer(wl_buffer)?
                .subsurface_buffer
                .lock()
                .unwrap();
            if held.is_none() {
                *held = Some(buffer.clone());
                return Some(wl_buffer.clone());
            }
        }
        let wl_buffer =
            buffer.create_buffer(&self.shm, self.dmabuf.as_ref(), &self.qh)?;
        cached.push(wl_buffer.clone());
        Some(wl_buffer)
    }
}

impl Drop for PresenterTarget {
    fn drop(&mut self) {
        self.buffers.values().flatten().for_each(|b| b.destroy());
    }
}

impl Debug for SubsurfacePresenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubsurfacePresenter").finish_non_exhaustive()
    }
}

impl PartialEq for SubsurfacePresenter {
    fn eq(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.0, &rhs.0)
    }
}

impl SubsurfacePresenter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a mapped subsurface is using this presenter.
    pub fn is_attached(&self) -> bool {
        self.0.lock().unwrap().target.is_some()
    }

    /// Latest presentation feedback of buffers shown with [`present`]; all
    /// zero while the compositor has not reported any (or lacks
    /// `wp_presentation`).
    ///
    /// [`present`]: SubsurfacePresenter::present
    pub fn timing(&self) -> PresentationTiming {
        *self.0.lock().unwrap().timing.lock().unwrap()
    }

    /// Attach `buffer` to the subsurface and commit it now. Returns `false`
    /// (and does nothing) while no subsurface uses this presenter.
    pub fn present(&self, buffer: &SubsurfaceBuffer) -> bool {
        let mut inner = self.0.lock().unwrap();
        let timing = inner.timing.clone();
        let Some(target) = inner.target.as_mut() else {
            return false;
        };
        let Some(wl_buffer) = target.wl_buffer(buffer) else {
            return false;
        };
        target.surface.attach(Some(&wl_buffer), 0, 0);
        target.surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
        if let Some(presentation) = &target.presentation {
            _ = presentation.feedback(
                &target.surface,
                &target.qh,
                FeedbackData(timing),
            );
        }
        target.surface.commit();
        if let Some(backend) = target.surface.backend().upgrade() {
            _ = Connection::from_backend(backend).flush();
        }
        inner.presented = true;
        true
    }

    fn attach_target(
        &self,
        instance: &SubsurfaceInstance,
        state: &SubsurfaceState,
    ) {
        let mut inner = self.0.lock().unwrap();
        if inner
            .target
            .as_ref()
            .is_some_and(|t| t.surface == instance.wl_surface)
        {
            return;
        }
        instance.wl_subsurface.set_desync();
        inner.target = Some(PresenterTarget {
            surface: instance.wl_surface.clone(),
            shm: state.wl_shm.clone(),
            dmabuf: state.wp_dmabuf.clone(),
            presentation: state.wp_presentation.clone(),
            qh: state.qh.clone(),
            buffers: HashMap::new(),
        });
        inner.presented = false;
        *inner.timing.lock().unwrap() = PresentationTiming::default();
    }

    fn detach(&self, surface: &WlSurface) {
        let mut inner = self.0.lock().unwrap();
        if inner.target.as_ref().is_some_and(|t| &t.surface == surface) {
            inner.target = None;
            inner.presented = false;
        }
    }
}

// create wl_buffer from BufferSource (avoid create_immed?)
// release
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct SubsurfaceState {
    pub wl_compositor: WlCompositor,
    pub wl_subcompositor: WlSubcompositor,
    pub wp_viewporter: WpViewporter,
    pub wl_shm: WlShm,
    pub wp_dmabuf: Option<ZwpLinuxDmabufV1>,
    pub wp_alpha_modifier: Option<WpAlphaModifierV1>,
    pub wp_presentation: Option<WpPresentation>,
    pub qh: QueueHandle<SctkState>,
    pub(crate) buffers: HashMap<WeakBufferSource, Vec<WlBuffer>>,
    pub(crate) unmapped_subsurfaces: Vec<SubsurfaceInstance>,
    pub new_iced_subsurfaces: Vec<(
        window::Id,
        WlSurface,
        window::Id,
        WlSubsurface,
        WlSurface,
        i32,
    )>,
}

impl SubsurfaceState {
    pub fn create_surface(&self) -> WlSurface {
        self.wl_compositor
            .create_surface(&self.qh, SurfaceData::new(None, 1))
    }

    pub fn update_surface_shm(
        &self,
        surface: &WlSurface,
        width: u32,
        height: u32,
        scale: f64,
        data: &[u8],
        offset: Vector,
    ) {
        let wp_viewport = self.wp_viewporter.get_viewport(
            &surface,
            &self.qh,
            cctk::sctk::globals::GlobalData,
        );
        let shm = ShmGlobal(&self.wl_shm);
        let mut pool =
            SlotPool::new(width as usize * height as usize * 4, &shm).unwrap();
        let (buffer, canvas) = pool
            .create_buffer(
                width as i32,
                height as i32,
                width as i32 * 4,
                wl_shm::Format::Argb8888,
            )
            .unwrap();
        canvas[0..width as usize * height as usize * 4].copy_from_slice(data);
        surface.damage_buffer(0, 0, width as i32, height as i32);
        buffer.attach_to(&surface);
        surface.offset(offset.x as i32, offset.y as i32);
        wp_viewport.set_destination(
            (width as f64 / scale) as i32,
            (height as f64 / scale) as i32,
        );
        surface.commit();
        wp_viewport.destroy();
    }

    fn create_subsurface(&self, parent: &WlSurface) -> SubsurfaceInstance {
        let wl_surface = self
            .wl_compositor
            .create_surface(&self.qh, SurfaceData::new(None, 1));

        // Use empty input region so parent surface gets pointer events
        let region = self.wl_compositor.create_region(&self.qh, ());
        wl_surface.set_input_region(Some(&region));
        region.destroy();

        let wl_subsurface = self.wl_subcompositor.get_subsurface(
            &wl_surface,
            parent,
            &self.qh,
            (),
        );

        let wp_viewport = self.wp_viewporter.get_viewport(
            &wl_surface,
            &self.qh,
            cctk::sctk::globals::GlobalData,
        );

        let wp_alpha_modifier_surface =
            self.wp_alpha_modifier.as_ref().map(|wp_alpha_modifier| {
                wp_alpha_modifier.get_surface(&wl_surface, &self.qh, ())
            });

        SubsurfaceInstance {
            wl_surface,
            wl_subsurface,
            wp_viewport,
            wp_alpha_modifier_surface,
            wl_buffer: None,
            presenter: None,
            bounds: None,
            wp_fractional_scale: None,
            transform: wl_output::Transform::Normal,
            z: 0,
            parent: parent.clone(),
        }
    }

    // Update `subsurfaces` from `view_subsurfaces`
    pub(crate) fn update_subsurfaces(
        &mut self,
        parent: &WlSurface,
        subsurfaces: &mut Vec<SubsurfaceInstance>,
        view_subsurfaces: &[SubsurfaceInfo],
    ) {
        // Subsurfaces aren't destroyed immediately to sync removal with parent
        // surface commit. Since `destroy` is immediate.
        //
        // They should be safe to destroy by the next time `update_subsurfaces`
        // is run.
        ICED_SUBSURFACES.with_borrow_mut(|surfaces| {
            surfaces.retain(|s| {
                !self
                    .unmapped_subsurfaces
                    .iter()
                    .any(|unmapped| unmapped.wl_surface == s.4)
            })
        });
        self.unmapped_subsurfaces.clear();

        // Remove cached `wl_buffers` for any `BufferSource`s that no longer exist.
        self.buffers.retain(|k, v| {
            let retain = k.0.strong_count() > 0;
            if !retain {
                v.iter().for_each(|b| b.destroy());
            }
            retain
        });

        // If view requested fewer subsurfaces than there currently are,
        // unmap excess.
        while view_subsurfaces.len() < subsurfaces.len() {
            let subsurface = subsurfaces.pop().unwrap();
            subsurface.unmap();
            self.unmapped_subsurfaces.push(subsurface);
        }
        let needs_sorting = subsurfaces.len() < view_subsurfaces.len()
            || !self.new_iced_subsurfaces.is_empty()
            || view_subsurfaces.iter().zip(subsurfaces.iter())
                .any(|(requested, current)| requested.z != current.z);

        // Create new subsurfaces if there aren't enough.
        while subsurfaces.len() < view_subsurfaces.len() {
            subsurfaces.push(self.create_subsurface(parent));
        }
        if needs_sorting {
            let mut sorted_subsurfaces: Vec<_> = view_subsurfaces
                .iter()
                .zip(subsurfaces.iter_mut())
                .map(|(subsurface_info, instance)| {
                    (
                        instance.parent.clone(),
                        instance.wl_subsurface.clone(),
                        instance.wl_surface.clone(),
                        // Use from `view_subsurfaces`; not updated in `subsurfaces`
                        // until `attach_and_commit`
                        subsurface_info.z,
                    )
                })
                .chain(self.new_iced_subsurfaces.clone().into_iter().map(
                    |(_, parent, _, wl_subsurface, wl_surface, z)| {
                        (parent.clone(), wl_subsurface, wl_surface, z)
                    },
                ))
                .chain(ICED_SUBSURFACES.with(|surfaces| {
                    let b = surfaces.borrow();
                    let v: Vec<_> = b
                        .iter()
                        .map(move |s| {
                            (s.1.clone(), s.3.clone(), s.4.clone(), s.5)
                        })
                        .collect();
                    v.into_iter()
                }))
                .collect();

            sorted_subsurfaces.sort_by(|a, b| a.3.cmp(&b.3));

            // Attach buffers to subsurfaces, set viewports, and commit.
            'outer: for (i, subsurface) in sorted_subsurfaces.iter().enumerate()
            {
                for prev in sorted_subsurfaces[0..i].iter().rev() {
                    if prev.0 == subsurface.0 {
                        // Fist surface that has `z` greater than 0, so place above parent,
                        // rather than previous subsurface.
                        if prev.3 < 0 && subsurface.3 >= 0 {
                            subsurface.1.place_above(&subsurface.0);
                        } else {
                            subsurface.1.place_above(&prev.2);
                        }
                        continue 'outer;
                    }
                }
                // No previous surface with same parent
                if subsurface.3 < 0 {
                    // Place below parent if z < 0
                    subsurface.1.place_below(&subsurface.0);
                } else {
                    subsurface.1.place_above(&subsurface.0);
                }
            }
        }
        if !self.new_iced_subsurfaces.is_empty() {
            ICED_SUBSURFACES.with(|surfaces| {
                surfaces.borrow_mut().append(&mut self.new_iced_subsurfaces);
            })
        };
        for (subsurface_data, subsurface) in
            view_subsurfaces.iter().zip(subsurfaces.iter_mut())
        {
            subsurface.attach_and_commit(subsurface_data, self);
        }
    }

    // Cache `wl_buffer` for use when `BufferSource` is used in future
    // (Avoid creating wl_buffer each buffer swap)
    fn insert_cached_wl_buffer(&mut self, buffer: WlBuffer) {
        let source = BufferData::for_buffer(&buffer).unwrap().source.clone();
        self.buffers.entry(source).or_default().push(buffer);
    }

    // Gets a cached `wl_buffer` for the `SubsurfaceBuffer`, if any. And stores `SubsurfaceBuffer`
    // reference to be releated on `wl_buffer` release.
    //
    // If `wl_buffer` isn't released, it is destroyed instead.
    fn get_cached_wl_buffer(
        &mut self,
        subsurface_buffer: &SubsurfaceBuffer,
    ) -> Option<WlBuffer> {
        let buffers = self.buffers.get_mut(&WeakBufferSource(
            Arc::downgrade(&subsurface_buffer.0.source),
        ))?;
        while let Some(buffer) = buffers.pop() {
            let mut subsurface_buffer_ref = buffer
                .data::<BufferData>()
                .unwrap()
                .subsurface_buffer
                .lock()
                .unwrap();
            if subsurface_buffer_ref.is_none() {
                *subsurface_buffer_ref = Some(subsurface_buffer.clone());
                drop(subsurface_buffer_ref);
                return Some(buffer);
            } else {
                buffer.destroy();
            }
        }
        None
    }
}

impl Drop for SubsurfaceState {
    fn drop(&mut self) {
        self.buffers
            .values()
            .flatten()
            .for_each(|buffer| buffer.destroy());
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SubsurfaceInstance {
    pub(crate) wl_surface: WlSurface,
    pub(crate) wl_subsurface: WlSubsurface,
    pub(crate) wp_viewport: WpViewport,
    pub(crate) wp_fractional_scale: Option<WpFractionalScaleV1>,
    pub(crate) wp_alpha_modifier_surface: Option<WpAlphaModifierSurfaceV1>,
    pub(crate) wl_buffer: Option<WlBuffer>,
    pub(crate) presenter: Option<SubsurfacePresenter>,
    pub(crate) bounds: Option<Rectangle<f32>>,
    pub(crate) transform: wl_output::Transform,
    pub(crate) z: i32,
    pub parent: WlSurface,
}

impl SubsurfaceInstance {
    fn set_presenter(
        &mut self,
        presenter: Option<&SubsurfacePresenter>,
        state: &SubsurfaceState,
    ) {
        if self.presenter.as_ref() == presenter {
            return;
        }
        if let Some(old) = self.presenter.take() {
            old.detach(&self.wl_surface);
            self.wl_subsurface.set_sync();
        }
        if let Some(new) = presenter {
            new.attach_target(self, state);
            self.presenter = Some(new.clone());
        }
    }

    // Placement/viewport update for a subsurface whose buffers come from a
    // `SubsurfacePresenter`. Holds the presenter lock so commits from the
    // presenting thread don't interleave.
    fn update_presented(&mut self, info: &SubsurfaceInfo) -> bool {
        let Some(presenter) = self.presenter.clone() else {
            return false;
        };
        let inner = presenter.0.lock().unwrap();
        if !inner.presented {
            return false;
        }
        let bounds_changed = self.bounds != Some(info.bounds);
        if bounds_changed {
            self.wl_subsurface
                .set_position(info.bounds.x as i32, info.bounds.y as i32);
            self.wp_viewport.set_destination(
                info.bounds.width as i32,
                info.bounds.height as i32,
            );
        }
        let transform_changed = self.transform != info.transform;
        if transform_changed {
            self.wl_surface.set_buffer_transform(info.transform);
        }
        if let Some(wp_alpha_modifier_surface) = &self.wp_alpha_modifier_surface
        {
            let alpha = (info.alpha.clamp(0.0, 1.0) * u32::MAX as f32) as u32;
            wp_alpha_modifier_surface.set_multiplier(alpha);
        }
        if bounds_changed || transform_changed {
            self.wl_surface.commit();
        }
        drop(inner);
        self.bounds = Some(info.bounds);
        self.transform = info.transform;
        self.z = info.z;
        true
    }

    // TODO correct damage? no damage/commit if unchanged?
    fn attach_and_commit(
        &mut self,
        info: &SubsurfaceInfo,
        state: &mut SubsurfaceState,
    ) {
        self.set_presenter(info.presenter.as_ref(), state);
        if self.update_presented(info) {
            return;
        }
        // Until the presenter shows its first buffer, the widget's buffer is
        // used. Lock so it can't race with a concurrent `present`.
        let presenter = self.presenter.clone();
        let guard = presenter.as_ref().map(|p| p.0.lock().unwrap());
        if guard.as_ref().is_some_and(|g| g.presented) {
            // `present` won the race; placement is applied on the next update.
            return;
        }

        let buffer_changed;

        let old_buffer = self.wl_buffer.take();
        let old_buffer_data =
            old_buffer.as_ref().and_then(|b| BufferData::for_buffer(&b));
        let buffer = if old_buffer_data.is_some_and(|b| {
            b.subsurface_buffer.lock().unwrap().as_ref() == Some(&info.buffer)
        }) {
            // Same "BufferSource" is already attached to this subsurface. Don't create new `wl_buffer`.
            buffer_changed = false;
            old_buffer.unwrap()
        } else {
            if let Some(old_buffer) = old_buffer {
                state.insert_cached_wl_buffer(old_buffer);
            }

            buffer_changed = true;

            if let Some(buffer) = state.get_cached_wl_buffer(&info.buffer) {
                buffer
            } else if let Some(buffer) = info.buffer.create_buffer(
                &state.wl_shm,
                state.wp_dmabuf.as_ref(),
                &state.qh,
            ) {
                buffer
            } else {
                // TODO log error
                self.wl_surface.attach(None, 0, 0);
                return;
            }
        };

        // XXX scale factor?
        let bounds_changed = self.bounds != Some(info.bounds);
        // wlroots seems to have issues changing buffer without running this
        if bounds_changed || buffer_changed {
            self.wl_subsurface
                .set_position(info.bounds.x as i32, info.bounds.y as i32);
            self.wp_viewport.set_destination(
                info.bounds.width as i32,
                info.bounds.height as i32,
            );
        }
        let transform_changed = self.transform != info.transform;
        if transform_changed {
            self.wl_surface.set_buffer_transform(info.transform);
        }
        if buffer_changed {
            self.wl_surface.attach(Some(&buffer), 0, 0);
            self.wl_surface.damage(0, 0, i32::MAX, i32::MAX);
        }
        if buffer_changed || bounds_changed || transform_changed {
            _ = self.wl_surface.frame(&state.qh, self.wl_surface.clone());
            self.wl_surface.commit();
        }

        if let Some(wp_alpha_modifier_surface) = &self.wp_alpha_modifier_surface
        {
            let alpha = (info.alpha.clamp(0.0, 1.0) * u32::MAX as f32) as u32;
            wp_alpha_modifier_surface.set_multiplier(alpha);
        }

        self.wl_buffer = Some(buffer);
        self.bounds = Some(info.bounds);
        self.transform = info.transform;
        self.z = info.z;
    }

    pub fn unmap(&self) {
        if let Some(presenter) = &self.presenter {
            presenter.detach(&self.wl_surface);
        }
        self.wl_surface.attach(None, 0, 0);
        self.wl_surface.commit();
    }
}

impl Drop for SubsurfaceInstance {
    fn drop(&mut self) {
        if let Some(presenter) = &self.presenter {
            presenter.detach(&self.wl_surface);
        }
        self.wp_viewport.destroy();
        self.wl_subsurface.destroy();
        self.wl_surface.destroy();
        if let Some(wl_buffer) = self.wl_buffer.as_ref() {
            wl_buffer.destroy();
        }
    }
}

#[derive(Debug)]
pub(crate) struct SubsurfaceInfo {
    pub buffer: SubsurfaceBuffer,
    pub bounds: Rectangle<f32>,
    pub alpha: f32,
    pub transform: wl_output::Transform,
    pub z: i32,
    pub presenter: Option<SubsurfacePresenter>,
}

thread_local! {
    static SUBSURFACES: RefCell<Vec<SubsurfaceInfo>> = RefCell::new(Vec::new());
    static ICED_SUBSURFACES: RefCell<Vec<(window::Id, WlSurface, window::Id, WlSubsurface, WlSurface, i32)>> = RefCell::new(Vec::new());
}

pub(crate) fn take_subsurfaces() -> Vec<SubsurfaceInfo> {
    SUBSURFACES.with(|subsurfaces| mem::take(&mut *subsurfaces.borrow_mut()))
}

pub(crate) fn is_subsurface(id: WindowId) -> bool {
    ICED_SUBSURFACES.with(|subsurfaces| {
        subsurfaces.borrow_mut().iter().any(|s| {
            winit::window::WindowId::from_raw(s.4.id().as_ptr() as usize) == id
        })
    })
}

pub(crate) fn subsurface_ids(parent: WindowId) -> Vec<WindowId> {
    ICED_SUBSURFACES.with(|subsurfaces| {
        subsurfaces
            .borrow_mut()
            .iter()
            .filter_map(|s| {
                if winit::window::WindowId::from_raw(s.1.id().as_ptr() as usize)
                    == parent
                {
                    Some(winit::window::WindowId::from_raw(
                        s.4.id().as_ptr() as usize
                    ))
                } else {
                    None
                }
            })
            .collect()
    })
}

pub(crate) fn remove_iced_subsurface(surface: &WlSurface) {
    ICED_SUBSURFACES.with(|surfaces| {
        surfaces
            .borrow_mut()
            .retain(|(_, _, _, _, s, _)| s != surface)
    })
}

#[must_use]
pub struct Subsurface {
    buffer: SubsurfaceBuffer,
    width: Length,
    height: Length,
    content_fit: ContentFit,
    alpha: f32,
    transform: wl_output::Transform,
    pub z: i32,
    presenter: Option<SubsurfacePresenter>,
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer> for Subsurface
where
    Renderer: renderer::Renderer,
{
    fn size(&self) -> Size<Length> {
        Size::new(self.width, self.height)
    }

    // Based on image widget
    fn layout(
        &mut self,
        _tree: &mut widget::Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let (width, height) = match self.transform {
            wl_output::Transform::_90
            | wl_output::Transform::_270
            | wl_output::Transform::Flipped90
            | wl_output::Transform::Flipped270 => {
                (self.buffer.height(), self.buffer.width())
            }
            _ => (self.buffer.width(), self.buffer.height()),
        };
        let buffer_size = Size::new(width as f32, height as f32);

        // TODO apply transform
        let raw_size = limits.resolve(self.width, self.height, buffer_size);

        let full_size = self.content_fit.fit(buffer_size, raw_size);

        let final_size = Size {
            width: match self.width {
                Length::Shrink => f32::min(raw_size.width, full_size.width),
                _ => raw_size.width,
            },
            height: match self.height {
                Length::Shrink => f32::min(raw_size.height, full_size.height),
                _ => raw_size.height,
            },
        };

        layout::Node::new(final_size)
    }

    fn draw(
        &self,
        _state: &widget::Tree,
        _renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        // Instead of using renderer, we need to add surface to a list that is
        // read by the iced-sctk shell.
        SUBSURFACES.with(|subsurfaces| {
            subsurfaces.borrow_mut().push(SubsurfaceInfo {
                buffer: self.buffer.clone(),
                bounds: layout.bounds(),
                alpha: self.alpha,
                transform: self.transform,
                z: self.z,
                presenter: self.presenter.clone(),
            })
        });
    }
}

impl Subsurface {
    pub fn new(buffer: SubsurfaceBuffer) -> Self {
        Self {
            buffer,
            // Matches defaults of image widget
            width: Length::Shrink,
            height: Length::Shrink,
            content_fit: ContentFit::Contain,
            alpha: 1.,
            transform: wl_output::Transform::Normal,
            z: 0,
            presenter: None,
        }
    }

    /// Let `presenter` show new buffers on this subsurface directly, see
    /// [`SubsurfacePresenter`].
    pub fn presenter(mut self, presenter: SubsurfacePresenter) -> Self {
        self.presenter = Some(presenter);
        self
    }

    pub fn width(mut self, width: Length) -> Self {
        self.width = width;
        self
    }

    pub fn height(mut self, height: Length) -> Self {
        self.height = height;
        self
    }

    pub fn content_fit(mut self, content_fit: ContentFit) -> Self {
        self.content_fit = content_fit;
        self
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// If `z` is less than 0, it will be below the main surface
    pub fn z(mut self, z: i32) -> Self {
        self.z = z;
        self
    }

    pub fn transform(mut self, transform: wl_output::Transform) -> Self {
        self.transform = transform;
        self
    }
}

impl<Message, Theme, Renderer> From<Subsurface>
    for Element<'static, Message, Theme, Renderer>
where
    Message: Clone,
    Renderer: renderer::Renderer,
{
    fn from(subsurface: Subsurface) -> Self {
        Self::new(subsurface)
    }
}

delegate_noop!(SctkState: ignore WpAlphaModifierV1);
delegate_noop!(SctkState: ignore WpAlphaModifierSurfaceV1);
