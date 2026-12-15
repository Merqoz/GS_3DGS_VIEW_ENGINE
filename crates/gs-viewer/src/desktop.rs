//! Desktop start-up: command line, logging and the native window.

use std::path::PathBuf;
use std::sync::Arc;

use eframe::{egui, egui_wgpu, wgpu};

use crate::StartItem;

fn parse_args() -> Vec<StartItem> {
    let mut items = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--demo") => items.push(StartItem::Demo),
            Some("--forest") => items.push(StartItem::Forest),
            Some("--terrain") => {
                let n = args
                    .next()
                    .and_then(|v| v.to_str().and_then(|s| s.parse().ok()))
                    .unwrap_or(1_000_000);
                items.push(StartItem::Terrain(n));
            }
            Some("--copies") => {
                let n = args
                    .next()
                    .and_then(|v| v.to_str().and_then(|s| s.parse().ok()))
                    .unwrap_or(1);
                items.push(StartItem::Copies(n));
            }
            Some("--ground") => {
                let half = args
                    .next()
                    .and_then(|v| v.to_str().and_then(|s| s.parse().ok()))
                    .unwrap_or(1000.0);
                items.push(StartItem::Ground(half));
            }
            Some("--scatter") => {
                let n = args
                    .next()
                    .and_then(|v| v.to_str().and_then(|s| s.parse().ok()))
                    .unwrap_or(100_000);
                items.push(StartItem::Scatter(n));
            }
            Some("--view") => match args
                .next()
                .and_then(|v| v.to_str().and_then(crate::parse_view))
            {
                Some(v) => items.push(StartItem::View(v)),
                None => eprintln!("--view needs X,Y,Z,DISTANCE,YAW,PITCH"),
            },
            Some("--help") | Some("-h") => {
                println!(
                    "gs-viewer [--copies N] [--view V] [--demo] [--forest] [--terrain N] [--ground HALF]\n\
                     \x20         [--scatter N] [FILE]...\n\n\
                     FILE          .ply, .splat, .sog, a zipped SOG scene or lod-meta.json\n\
                     --copies N    give the objects that follow N copies on a grid\n\
                     --view V      start at a view: X,Y,Z,DISTANCE,YAW,PITCH (orbit\n\
                     \x20             centre, distance, angles in degrees; see Camera)\n\
                     --demo        load the built-in test scene\n\
                     --forest      the Forest demo: 100,000 trees on a 2 x 2 km ground\n\
                     --terrain N   generate an N-splat landscape (performance test)\n\
                     --ground HALF add a flat ground plane, HALF metres each way\n\
                     --scatter N   spread N brush copies of the first object loaded\n\
                     \x20             over the ground (as the Scatter button does)"
                );
                std::process::exit(0);
            }
            _ => items.push(StartItem::File(PathBuf::from(a))),
        }
    }
    items
}

pub fn run() -> eframe::Result {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .init();

    let files = parse_args();

    // Native backends only (Vulkan / Metal / DX12): the renderer needs compute
    // shaders, which the OpenGL fallback cannot provide. WGPU_BACKEND overrides.
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        setup.instance_descriptor.backends = wgpu::Backends::PRIMARY;
    }
    setup.device_descriptor = Arc::new(gs_render::headless::device_descriptor);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GS 3DGS View Engine")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([640.0, 400.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: 0,
        multisampling: 0,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "GS 3DGS View Engine",
        options,
        Box::new(move |cc| Ok(Box::new(crate::app::ViewerApp::new(cc, files)?))),
    )
}
