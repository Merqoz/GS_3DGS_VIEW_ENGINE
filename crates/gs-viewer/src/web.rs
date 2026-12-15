//! Browser start-up and file access (wasm32 only).
//!
//! The page (`index.html`) provides a canvas with the id `the_canvas_id`. The
//! viewer needs WebGPU: the renderer uses compute shaders, which WebGL lacks.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::Sender;

use eframe::egui;
use eframe::{egui_wgpu, wgpu};
use wasm_bindgen::JsCast as _;
use wasm_bindgen::prelude::*;

use crate::StartItem;

/// A file the browser has read: its name, and its bytes or why reading failed.
pub type Incoming = (String, Result<Vec<u8>, String>);

/// The browser build holds the file and the parsed scene in wasm memory
/// (4 GiB at most, and less in practice), so bigger files need the desktop app.
const MAX_FILE_BYTES: f64 = 1.5e9;

/// Starts the viewer in the page's canvas.
pub fn start() {
    eframe::WebLogger::init(log::LevelFilter::Info).ok();

    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    setup.device_descriptor = Arc::new(gs_render::headless::device_descriptor);
    let options = eframe::WebOptions {
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };

    wasm_bindgen_futures::spawn_local(async move {
        let Some(document) = web_sys::window().and_then(|w| w.document()) else {
            log::error!("no document");
            return;
        };
        let Some(canvas) = document
            .get_element_by_id("the_canvas_id")
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        else {
            log::error!("the page has no <canvas id=\"the_canvas_id\">");
            return;
        };
        let result = eframe::WebRunner::new()
            .start(
                canvas,
                options,
                Box::new(|cc| {
                    let start = start_items(&cc.integration_info.web_info.location.query_map);
                    Ok(Box::new(crate::app::ViewerApp::new(cc, start)?))
                }),
            )
            .await;
        let status = document.get_element_by_id("loading_text");
        match result {
            Ok(()) => {
                if let Some(s) = status {
                    s.remove();
                }
            }
            Err(e) => {
                let detail = e.as_string().unwrap_or_else(|| format!("{e:?}"));
                log::error!("the viewer could not start: {detail}");
                if let Some(s) = status {
                    show_start_error(&document, &s, &detail);
                }
            }
        }
    });
}

/// `?demo` and `?terrain=N` in the page URL load a scene at start-up;
/// `?copies=N` gives it N copies; `?view=X,Y,Z,DIST,YAW,PITCH` sets the camera;
/// `?ground=HALF` adds a ground plane and `?scatter=N` spreads N copies of
/// the first object loaded over it; `?forest` starts the Forest demo.
fn start_items(query: &BTreeMap<String, Vec<String>>) -> Vec<StartItem> {
    let mut items = Vec::new();
    if let Some(v) = query
        .get("view")
        .and_then(|v| v.first())
        .and_then(|v| crate::parse_view(v))
    {
        items.push(StartItem::View(v));
    }
    if let Some(n) = query
        .get("copies")
        .and_then(|v| v.first())
        .and_then(|v| v.parse::<u32>().ok())
    {
        items.push(StartItem::Copies(n));
    }
    if let Some(values) = query.get("ground") {
        let half: f32 = values
            .first()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000.0);
        items.push(StartItem::Ground(half.clamp(1.0, 20_000.0)));
    }
    if let Some(values) = query.get("scatter") {
        let n: u32 = values
            .first()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100_000);
        items.push(StartItem::Scatter(n.clamp(1, 1 << 20)));
    }
    if query.contains_key("demo") {
        items.push(StartItem::Demo);
    }
    if query.contains_key("forest") {
        items.push(StartItem::Forest);
    }
    if let Some(values) = query.get("terrain") {
        let n: usize = values
            .first()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000_000);
        items.push(StartItem::Terrain(n.clamp(1, 10_000_000)));
    }
    items
}

fn show_start_error(document: &web_sys::Document, status: &web_sys::Element, detail: &str) {
    let has_webgpu = web_sys::window().is_some_and(|w| {
        js_sys::Reflect::has(&w.navigator(), &JsValue::from_str("gpu")).unwrap_or(false)
    });
    if has_webgpu {
        status.set_inner_html(
            "<p><b>The viewer could not start.</b></p>\
             <p>This browser has WebGPU, but it could not be set up on this GPU.</p>",
        );
        if let Ok(pre) = document.create_element("pre") {
            pre.set_text_content(Some(detail));
            let _ = status.append_child(&pre);
        }
    } else {
        status.set_inner_html(
            "<p><b>This browser has no WebGPU, which the viewer needs.</b></p>\
             <p>Try a current Chrome or Edge, Safari 26 or later, or Firefox 141 or \
             later on Windows. The desktop app runs without a browser.</p>",
        );
    }
}

/// A hidden `<input type="file">`. Chosen files are read and sent to the app.
pub struct FilePicker {
    input: web_sys::HtmlInputElement,
    _on_change: Closure<dyn FnMut()>,
}

impl FilePicker {
    pub fn new(ctx: egui::Context, tx: Sender<Incoming>) -> Option<Self> {
        let document = web_sys::window()?.document()?;
        let input: web_sys::HtmlInputElement =
            document.create_element("input").ok()?.dyn_into().ok()?;
        input.set_type("file");
        input.set_multiple(true);
        input.set_accept(".ply,.splat,.sog,.zip");
        input.set_attribute("style", "display: none").ok()?;
        document.body()?.append_child(&input).ok()?;
        let chosen = input.clone();
        let on_change = Closure::<dyn FnMut()>::new(move || {
            if let Some(files) = chosen.files() {
                for i in 0..files.length() {
                    if let Some(file) = files.get(i) {
                        read_file(file, &ctx, &tx);
                    }
                }
            }
            // Lets the same file be chosen again later.
            chosen.set_value("");
        });
        input.set_onchange(Some(on_change.as_ref().unchecked_ref()));
        Some(Self {
            input,
            _on_change: on_change,
        })
    }

    /// Opens the browser's file chooser. Browsers allow this only shortly
    /// after a click or key press, which is when egui reports buttons and
    /// shortcuts.
    pub fn open(&self) {
        self.input.click();
    }
}

impl Drop for FilePicker {
    fn drop(&mut self) {
        self.input.remove();
    }
}

/// The page runs on a touch screen.
pub fn touch_screen() -> bool {
    web_sys::window().is_some_and(|w| w.navigator().max_touch_points() > 0)
}

/// A phone: a touch screen whose short side is under 820 CSS pixels.
pub fn phone_like() -> bool {
    let Some(w) = web_sys::window() else {
        return false;
    };
    let px = |v: Result<JsValue, JsValue>| v.ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
    let short = px(w.inner_width()).min(px(w.inner_height()));
    touch_screen() && short > 0.0 && short < 820.0
}

/// Downloads `url` (relative to the page) and hands it to the app as the
/// file `name`, as if it had been dropped on the page.
pub fn fetch_file(url: &str, name: String, ctx: &egui::Context, tx: &Sender<Incoming>) {
    let (url, ctx, tx) = (url.to_string(), ctx.clone(), tx.clone());
    wasm_bindgen_futures::spawn_local(async move {
        let result = fetch_bytes(&url)
            .await
            .map_err(|e| format!("could not download {url}: {e}"));
        let _ = tx.send((name, result));
        ctx.request_repaint();
    });
}

async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
    let js_error = |e: JsValue| e.as_string().unwrap_or_else(|| format!("{e:?}"));
    let window = web_sys::window().ok_or("no window")?;
    let response: web_sys::Response =
        wasm_bindgen_futures::JsFuture::from(window.fetch_with_str(url))
            .await
            .map_err(js_error)?
            .dyn_into()
            .map_err(js_error)?;
    if !response.ok() {
        return Err(format!("HTTP {}", response.status()));
    }
    let buffer = wasm_bindgen_futures::JsFuture::from(response.array_buffer().map_err(js_error)?)
        .await
        .map_err(js_error)?;
    Ok(js_sys::Uint8Array::new(&buffer).to_vec())
}

/// Reads a file dropped on the page.
pub fn read_dropped(file: &egui::DroppedFileHandle, ctx: &egui::Context, tx: &Sender<Incoming>) {
    if let Some(f) = file.web_file() {
        read_file(f.clone(), ctx, tx);
        return;
    }
    let (file, ctx, tx) = (file.clone(), ctx.clone(), tx.clone());
    wasm_bindgen_futures::spawn_local(async move {
        let name = file.path().display().to_string();
        let bytes = file.bytes_async().await;
        let _ = tx.send((name, bytes));
        ctx.request_repaint();
    });
}

fn read_file(file: web_sys::File, ctx: &egui::Context, tx: &Sender<Incoming>) {
    let name = file.name();
    if file.size() > MAX_FILE_BYTES {
        let msg = format!(
            "{:.1} GB is more than the browser version can hold (1.5 GB); \
             use the desktop app for this file",
            file.size() / 1e9
        );
        let _ = tx.send((name, Err(msg)));
        ctx.request_repaint();
        return;
    }
    let (ctx, tx) = (ctx.clone(), tx.clone());
    wasm_bindgen_futures::spawn_local(async move {
        let bytes = wasm_bindgen_futures::JsFuture::from(file.array_buffer())
            .await
            .map(|buffer| js_sys::Uint8Array::new(&buffer).to_vec())
            .map_err(|e| {
                let detail = e.as_string().unwrap_or_else(|| format!("{e:?}"));
                format!("the browser could not read the file ({detail})")
            });
        let _ = tx.send((name, bytes));
        ctx.request_repaint();
    });
}
