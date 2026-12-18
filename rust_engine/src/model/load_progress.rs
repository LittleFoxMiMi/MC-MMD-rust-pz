//! 线程隔离的本地主角色模型加载进度与取消状态
//!
//! 仅对显式调用 `begin_local_load()` 的加载线程生效，避免后台 NPC/武器/手办或
//! `AsyncModelPipeline` 副本加载污染主角色进度条或被误取消。

use std::cell::Cell;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::RwLock;

/// 原生加载阶段编码（Java 侧映射为多语言阶段文本）
pub const STAGE_IDLE: u32 = 0;
pub const STAGE_SCAN_PACKAGE: u32 = 1;
pub const STAGE_PARSE_PREFABS: u32 = 2;
pub const STAGE_EXTRACT_ASSETS: u32 = 3;
pub const STAGE_BUILD_MATERIALS: u32 = 4;
pub const STAGE_LOAD_MESH: u32 = 5;
pub const STAGE_COMPILE_RUNTIME: u32 = 6;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static CANCELLED: AtomicBool = AtomicBool::new(false);
static PERMILLE: AtomicU32 = AtomicU32::new(0);
static STAGE: AtomicU32 = AtomicU32::new(STAGE_IDLE);
static DETAIL: RwLock<String> = RwLock::new(String::new());

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// 在本地主角色加载线程入口调用：开启本线程进度上报并重置全局进度状态
pub fn begin_local_load() {
    TRACK_THIS_THREAD.with(|c| c.set(true));
    CANCELLED.store(false, Ordering::Release);
    PERMILLE.store(0, Ordering::Release);
    STAGE.store(STAGE_SCAN_PACKAGE, Ordering::Release);
    if let Ok(mut d) = DETAIL.write() {
        d.clear();
    }
    ACTIVE.store(true, Ordering::Release);
}

/// 在本地主角色加载线程 `finally` 中调用：关闭本线程进度上报
pub fn end_local_load() {
    let was_tracked = TRACK_THIS_THREAD.with(|c| c.replace(false));
    if was_tracked {
        ACTIVE.store(false, Ordering::Release);
    }
}

/// 请求取消当前本地主角色模型加载（可由任意 UI/渲染线程调用）
pub fn request_cancel() {
    CANCELLED.store(true, Ordering::Release);
}

/// 当前线程是否正在追踪本地主角色加载
#[inline]
pub fn is_tracked_thread() -> bool {
    TRACK_THIS_THREAD.with(|c| c.get())
}

/// 当前追踪线程是否收到取消请求
#[inline]
pub fn is_cancelled() -> bool {
    is_tracked_thread() && CANCELLED.load(Ordering::Acquire)
}

/// 上报进度（`permille` 范围 0..=1000），仅在追踪线程上生效，且保持单调递增
pub fn report(permille: u32, stage: u32, detail: impl AsRef<str>) {
    if !is_tracked_thread() {
        return;
    }
    let clamped = permille.min(1000);
    // 保持单调不倒退
    let mut prev = PERMILLE.load(Ordering::Relaxed);
    while clamped > prev {
        match PERMILLE.compare_exchange_weak(prev, clamped, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
    STAGE.store(stage, Ordering::Release);
    if let Ok(mut d) = DETAIL.write() {
        let s = detail.as_ref();
        if d.as_str() != s {
            d.clear();
            d.push_str(s);
        }
    }
}

/// 读取当前进度快照，格式为 `"{active}|{permille}|{stage}|{detail}"`
pub fn snapshot_pipe_string() -> String {
    let active = if ACTIVE.load(Ordering::Acquire) { 1 } else { 0 };
    let permille = PERMILLE.load(Ordering::Acquire);
    let stage = STAGE.load(Ordering::Acquire);
    let detail = DETAIL.read().map(|d| d.clone()).unwrap_or_default();
    let sanitized = detail.replace('|', " ").replace('\n', " ").replace('\r', "");
    format!("{}|{}|{}|{}", active, permille, stage, sanitized)
}

/// 带字节进度上报与取消检查的 `Read` 包装器（用于 `.tar.gz` 流式读取）
pub struct ProgressReader<R> {
    inner: R,
    total_bytes: u64,
    read_bytes: u64,
    start_permille: u32,
    end_permille: u32,
    stage: u32,
    last_reported: u32,
}

impl<R: Read> ProgressReader<R> {
    pub fn new(
        inner: R,
        total_bytes: u64,
        start_permille: u32,
        end_permille: u32,
        stage: u32,
    ) -> Self {
        Self {
            inner,
            total_bytes: total_bytes.max(1),
            read_bytes: 0,
            start_permille,
            end_permille,
            stage,
            last_reported: start_permille,
        }
    }
}

impl<R: Read> Read for ProgressReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Model load cancelled",
            ));
        }
        let n = self.inner.read(buf)?;
        if n > 0 && is_tracked_thread() {
            self.read_bytes = self.read_bytes.saturating_add(n as u64);
            let span = self.end_permille.saturating_sub(self.start_permille);
            let frac = ((self.read_bytes.min(self.total_bytes) * span as u64) / self.total_bytes) as u32;
            let cur = self.start_permille + frac;
            if cur >= self.last_reported + 4 || cur == self.end_permille {
                self.last_reported = cur;
                let pct = ((self.read_bytes.min(self.total_bytes) * 100) / self.total_bytes).min(100);
                report(cur, self.stage, format!("{}%", pct));
            }
        }
        Ok(n)
    }
}
