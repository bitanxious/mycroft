use crate::include::common::bitdepth::BitDepth;
use crate::include::common::bitdepth::BitDepth16;
use crate::include::common::bitdepth::BitDepth8;
use crate::include::dav1d::data::Rav1dData;
use crate::include::dav1d::dav1d::Rav1dSettings;
use crate::include::dav1d::headers::Rav1dPixelLayout;
use crate::include::dav1d::picture::Rav1dPicture;
use crate::include::dav1d::picture::Rav1dPictureDataComponent;
use crate::include::dav1d::picture::Rav1dPictureDataComponentOffset;
use crate::src::c_arc::CArc;
use crate::src::c_box::CBox;
use crate::src::internal::Rav1dContext;
use crate::src::internal::Rav1dFrameData;
use crate::src::internal::Rav1dTaskContext;
use crate::src::internal::Rav1dTileState;
use crate::src::internal::Rav1dTileStateContext;
use crate::src::internal::TileStateRef;
use crate::src::levels::Av1Block;
use crate::src::lib::rav1d_get_picture;
use crate::src::lib::rav1d_open;
use crate::src::lib::rav1d_send_data;
use crate::src::strided::Strided as _;
use crate::src::tables::TxfmInfo;
use mixing::Coder;
use mixing::Edges;

const MOST_PIXELS: u32 = 4_096 * 4_096;

pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub bits: u8,
    pub halved: (bool, bool),
    pub planes: [Vec<u16>; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeError;

pub fn decode(obus: &[u8], coder: Option<Coder>) -> Result<(Picture, Option<Coder>), DecodeError> {
    let settings = Rav1dSettings {
        n_threads: 1,
        max_frame_delay: 1,
        frame_size_limit: MOST_PIXELS,
        logger: None,
        ..Default::default()
    };
    let context = rav1d_open(&settings).map_err(|_| DecodeError)?;
    *context.coder.lock() = coder.map(Box::new);
    let bytes = CArc::wrap(CBox::from_box(obus.into())).map_err(|_| DecodeError)?;
    rav1d_send_data(&context, &mut Rav1dData::from(bytes)).map_err(|_| DecodeError)?;
    let mut picture = Rav1dPicture::default();
    rav1d_get_picture(&context, &mut picture).map_err(|_| DecodeError)?;
    let coder = context.coder.lock().take().map(|coder| *coder);
    Ok((copy_out(&picture)?, coder))
}

fn copy_out(picture: &Rav1dPicture) -> Result<Picture, DecodeError> {
    let header = picture.frame_hdr.as_ref().ok_or(DecodeError)?;
    let data = picture.data.as_ref().ok_or(DecodeError)?;
    if header.tiling.cols != 1 || header.tiling.rows != 1 {
        return Err(DecodeError);
    }
    let (width, height) = (picture.p.w as usize, picture.p.h as usize);
    let halved = halved(picture.p.layout);
    let across = width.div_ceil(1 + usize::from(halved.0));
    let down = height.div_ceil(1 + usize::from(halved.1));
    let copy = |plane: usize, width, height| match picture.p.bpc {
        8 => copy_plane::<BitDepth8>(&data.data[plane], width, height),
        _ => copy_plane::<BitDepth16>(&data.data[plane], width, height),
    };
    let colour = |plane| match picture.p.layout {
        Rav1dPixelLayout::I400 => Vec::new(),
        _ => copy(plane, across, down),
    };
    Ok(Picture {
        width,
        height,
        bits: picture.p.bpc,
        halved,
        planes: [copy(0, width, height), colour(1), colour(2)],
    })
}

fn copy_plane<BD: BitDepth>(
    plane: &Rav1dPictureDataComponent,
    width: usize,
    height: usize,
) -> Vec<u16> {
    let start = plane.with_offset::<BD>();
    let stride = start.pixel_stride::<BD>();
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        let line = start + row as isize * stride;
        out.extend(line.slice::<BD>(width).iter().map(|&pixel| {
            let pixel: i32 = pixel.into();
            pixel as u16
        }));
    }
    out
}

pub(crate) fn begin(context: &Rav1dContext, length: usize) -> Option<Box<Coder>> {
    let mut coder = context.coder.lock().take()?;
    coder.begin_tile(length);
    Some(coder)
}

pub(crate) fn halved(layout: Rav1dPixelLayout) -> (bool, bool) {
    (
        layout != Rav1dPixelLayout::I444,
        layout == Rav1dPixelLayout::I420,
    )
}

pub(crate) fn dequantizer(
    f: &Rav1dFrameData,
    ts: &Rav1dTileState,
    b: &Av1Block,
    plane: usize,
) -> u16 {
    let table = match ts.dq.get() {
        TileStateRef::Frame => &f.dq,
        TileStateRef::Local => &ts.dqmem,
    };
    table[b.seg_id.get()][plane][1].get()
}

pub(crate) fn observe<BD: BitDepth>(
    f: &Rav1dFrameData,
    t: &Rav1dTaskContext,
    b: &Av1Block,
    ts_c: Option<&mut Rav1dTileStateContext>,
    plane: usize,
    size: &TxfmInfo,
    destination: Rav1dPictureDataComponentOffset,
) {
    let Some(coder) = ts_c.and_then(|ts_c| ts_c.msac.coder.as_mut()) else {
        return;
    };
    let (across, down) = match plane {
        0 => (false, false),
        _ => halved(f.cur.p.layout),
    };
    let stride = destination.pixel_stride::<BD>();
    let edges = Edges {
        x: (t.b.x >> i32::from(across)) as usize,
        y: (t.b.y >> i32::from(down)) as usize,
        width: usize::from(size.w) * 4,
        height: usize::from(size.h) * 4,
        step: dequantizer(f, &f.ts[t.ts], b, plane).into(),
    };
    coder.observe(edges, |x, y| {
        (*(destination + (y * stride + x)).index::<BD>()).into()
    });
}
