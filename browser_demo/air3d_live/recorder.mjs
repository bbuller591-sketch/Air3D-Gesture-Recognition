const $ = id => document.getElementById(id);

export function initRecorder() {
  const video = $('video');
  const overlay = $('overlay');
  const scene = $('scene');
  const startBtn = $('recStart');
  const stopBtn = $('recStop');
  const downloadBtn = $('recDownload');
  const timerEl = $('recTimer');
  const statusEl = $('recStatus');
  const previewSlot = $('recPreviewSlot');

  let recorder = null;
  let captureStream = null;
  let captureTrack = null;
  let manualFrameCapture = false;
  let chunks = [];
  let startedAt = 0;
  let timer = 0;
  let lastBlob = null;
  let lastName = '';
  let objectUrl = null;
  let finalMessage = '录制完成，可以下载合成视频。';

  const output = document.createElement('canvas');
  output.width = 960;
  output.height = 540;
  // The small visible preview also keeps the compositor in the rendered document.
  output.setAttribute('aria-label', '同步录制合成预览');
  output.style.cssText = 'display:none;width:100%;max-width:480px;height:auto;aspect-ratio:16/9;border:1px solid #cbdce1;border-radius:8px;margin-top:12px;background:#132b37';
  (previewSlot || document.body).appendChild(output);
  const ctx = output.getContext('2d', { alpha: false });

  const roundRect = (x, y, w, h, r, fill, stroke) => {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke(); }
  };

  function fitImage(source, x, y, w, h, mirror = false) {
    if (!source) return;
    const sw = source.videoWidth || source.width;
    const sh = source.videoHeight || source.height;
    if (!sw || !sh) return;
    const scale = Math.min(w / sw, h / sh);
    const dw = sw * scale;
    const dh = sh * scale;
    const dx = x + (w - dw) / 2;
    const dy = y + (h - dh) / 2;
    ctx.save();
    if (mirror) {
      ctx.translate(dx + dw, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(source, 0, dy, dw, dh);
    } else {
      ctx.drawImage(source, dx, dy, dw, dh);
    }
    ctx.restore();
  }

  function text(value, x, y, size = 24, color = '#193643', weight = 500) {
    ctx.fillStyle = color;
    ctx.font = `${weight} ${size}px Inter, Arial, sans-serif`;
    ctx.fillText(String(value ?? '—'), x, y);
  }

  function drawFrame() {
    // Draw with a 1920x1080 logical layout, scaled to a lightweight 960x540 stream.
    const W = 1920;
    const H = 1080;
    ctx.setTransform(output.width / W, 0, 0, output.height / H, 0, 0);
    ctx.fillStyle = '#edf2f3';
    ctx.fillRect(0, 0, W, H);

    // Header
    ctx.fillStyle = '#132b37';
    ctx.fillRect(0, 0, W, 112);
    text('AIR-3D INSPECTOR', 52, 54, 40, '#eef9fa', 700);
    text('REAL-TIME HAND GESTURE · 3D INTERACTION', 54, 84, 22, '#a4c2ca', 500);
    const modelLabel = $('model')?.selectedOptions?.[0]?.textContent || 'M1';
    text('MODEL  ' + modelLabel, 1380, 62, 26, '#d9eef0', 600);
    text(new Date().toLocaleString(), 1600, 91, 20, '#a4c2ca', 400);

    // Main cards
    roundRect(48, 140, 790, 650, 18, '#ffffff', '#d3dfe2');
    roundRect(862, 140, 1010, 650, 18, '#ffffff', '#d3dfe2');
    text('01  CAMERA INPUT + HAND LANDMARKS', 76, 188, 30, '#193643', 700);
    text('02  LIVE 3D SCENE', 892, 188, 30, '#193643', 700);

    // Camera viewport
    roundRect(72, 214, 742, 520, 10, '#102431', '#243c4a');
    const mirrored = !!$('mirror')?.checked;
    if (video && video.readyState >= 2 && video.videoWidth > 0) {
      fitImage(video, 80, 222, 726, 504, mirrored);
      if (overlay && overlay.width > 0 && overlay.height > 0) {
        fitImage(overlay, 80, 222, 726, 504, mirrored);
      }
    } else {
      text('WAITING FOR CAMERA', 270, 475, 32, '#b8d1d8', 600);
      text('Start the camera to begin the live demo', 230, 515, 22, '#8daab3', 400);
    }

    // 3D scene canvas (same live canvas used by the page)
    roundRect(886, 214, 962, 520, 10, '#101d29', '#243c4a');
    if (scene && scene.width > 0 && scene.height > 0) {
      fitImage(scene, 892, 220, 950, 508, false);
    }

    // Recognition / runtime panel
    roundRect(48, 812, 1824, 220, 18, '#ffffff', '#d3dfe2');
    text('LIVE RECOGNITION', 78, 858, 26, '#607580', 700);
    text($('currentGesture')?.textContent || 'Waiting', 78, 906, 44, '#146b76', 700);
    text('CONFIDENCE  ' + ($('currentConfidence')?.textContent || '—'), 78, 946, 24, '#607580', 500);

    text('CONTROL STATE', 610, 858, 26, '#607580', 700);
    text($('currentControl')?.textContent || 'IDLE', 610, 906, 36, '#193643', 700);
    text('LAST EVENT  ' + ($('lastConfirmed')?.textContent || '—'), 610, 946, 24, '#607580', 500);

    text('RUNTIME DIAGNOSTICS', 1220, 858, 26, '#607580', 700);
    text('FPS  ' + ($('speed')?.textContent || '—'), 1220, 906, 30, '#193643', 600);
    text('MediaPipe  ' + ($('mpms')?.textContent || '—') + '     ONNX  ' + ($('lat')?.textContent || '—'), 1220, 946, 24, '#607580', 500);
    text('Local browser processing · no audio is recorded', 78, 1000, 20, '#82959d', 400);

    // Recording badge and elapsed time
    if (recorder?.state === 'recording') {
      roundRect(1640, 132, 210, 48, 12, '#a92f3b', null);
      ctx.beginPath();
      ctx.arc(1668, 156, 8, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      text('REC  ' + formatTime(performance.now() - startedAt), 1690, 164, 24, '#ffffff', 700);
    }
  }

  function formatTime(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    return String(Math.floor(total / 60)).padStart(2, '0') + ':' +
      String(total % 60).padStart(2, '0');
  }

  function renderFrame() {
    window.demo = window.demo || {};
    window.demo.recorderHookCalls = (window.demo.recorderHookCalls || 0) + 1;
    window.demo.recorderState = recorder?.state || 'not-created';
    if (!recorder || recorder.state !== 'recording') return;
    const frameStart = performance.now();
    drawFrame();
    if (manualFrameCapture && captureTrack?.requestFrame) captureTrack.requestFrame();
    if (window.demo) {
      window.demo.recordingFrameCount = (window.demo.recordingFrameCount || 0) + 1;
      window.demo.recordingFrameTimeMs = performance.now() - frameStart;
      window.demo.recorderState = recorder.state;
      window.demo.captureTrackState = captureTrack?.readyState || 'none';
    }
    timerEl.textContent = formatTime(performance.now() - startedAt);
  }
  // The main recognition loop calls this after each processed camera frame.
  // This keeps recording aligned with the exact live inference/scene update.
  window.demoRecorderFrame = renderFrame;

  function setIdle(message) {
    startBtn.disabled = false;
    stopBtn.disabled = true;
    timerEl.textContent = '00:00';
    if (message) statusEl.textContent = message;
    window.demo = window.demo || {};
    window.demo.recording = false;
  }

  function stopRecording(message = '录制完成，可以下载合成视频。') {
    if (!recorder || recorder.state !== 'recording') return;
    finalMessage = message;
    clearInterval(timer);
    statusEl.textContent = '正在封装视频…';
    stopBtn.disabled = true;
    recorder.stop();
  }

  startBtn.addEventListener('click', () => {
    if (!video || video.readyState < 2 || video.paused || !video.srcObject) {
      statusEl.textContent = '请先开启本地摄像头并等待画面稳定，再启动同步录制。';
      return;
    }
    if (!window.MediaRecorder || !output.captureStream) {
      statusEl.textContent = '当前浏览器不支持 Canvas captureStream / MediaRecorder。建议使用最新版 Chrome 或 Edge。';
      return;
    }
    try {
      chunks = [];
      lastBlob = null;
      window.demo = window.demo || {};
      window.demo.recorderDataEvents = 0;
      window.demo.recordingFrameCount = 0;
      window.demo.recordingFrameTimeMs = 0;
      window.demo.recorderTrackEnded = false;
      downloadBtn.disabled = true;
      if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
      output.style.display = 'block';
      drawFrame();
      // Request one composite frame after each completed inference result.
      // This avoids capturing stale frames between camera/landmark updates.
      captureStream = output.captureStream(0);
      captureTrack = captureStream.getVideoTracks()[0] || null;
      manualFrameCapture = !!captureTrack && typeof captureTrack.requestFrame === 'function';
      if (!manualFrameCapture) {
        captureStream.getTracks().forEach(track => track.stop());
        captureStream = output.captureStream(15);
        captureTrack = captureStream.getVideoTracks()[0] || null;
      }
      // WebM is the most consistently supported MediaRecorder output in Chromium.
      // MP4 remains a fallback for browsers that do not expose a WebM encoder.
      const candidates = [
        'video/webm;codecs=vp8',
        'video/webm;codecs=vp9',
        'video/webm',
        'video/mp4;codecs=avc1.42E01E',
        'video/mp4'
      ];
      const mime = candidates.find(type => MediaRecorder.isTypeSupported(type)) || '';
      captureTrack?.addEventListener('ended', () => { if (window.demo) window.demo.recorderTrackEnded = true; }, { once: true });
      recorder = new MediaRecorder(captureStream, mime
        ? { mimeType: mime, videoBitsPerSecond: 2000000 }
        : { videoBitsPerSecond: 2000000 });
      recorder.ondataavailable = event => {
        if (event.data && event.data.size) chunks.push(event.data);
        window.demo = window.demo || {};
        window.demo.recorderDataEvents = (window.demo.recorderDataEvents || 0) + 1;
      };
      recorder.onerror = event => {
        window.demo = window.demo || {};
        window.demo.recorderError = event.error?.message || event.error?.name || 'MediaRecorder error';
        statusEl.textContent = '录制错误：' + window.demo.recorderError;
        stopRecording('录制异常结束。');
      };
      recorder.onstop = () => {
        if (captureStream) {
          captureStream.getTracks().forEach(track => track.stop());
          captureStream = null;
        }
        lastBlob = new Blob(chunks, { type: recorder.mimeType || 'video/webm' });
        window.demo = window.demo || {};
        window.demo.recordingBlob = lastBlob;
        const ext = lastBlob.type.includes('mp4') ? 'mp4' : 'webm';
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        lastName = 'Air3D_Demo_' + stamp + '.' + ext;
        downloadBtn.disabled = !lastBlob.size;
        window.demo = window.demo || {};
        window.demo.recordingResult = {
          mimeType: lastBlob.type, bytes: lastBlob.size, fileName: lastName,
          width: output.width, height: output.height, nominalFps: 15, syncMode: 'per_inference_frame',
          chunks: chunks.length, dataEvents: window.demo.recorderDataEvents || 0,
          renderedFrames: window.demo.recordingFrameCount || 0,
          lastFrameDrawMs: window.demo.recordingFrameTimeMs || 0,
          manualFrameCapture,
          trackStateAtStop: captureTrack?.readyState || 'none',
          trackEnded: window.demo.recorderTrackEnded || false,
          hookCalls: window.demo.recorderHookCalls || 0,
          recorderState: window.demo.recorderState || 'unknown',
          trackSettings: window.demo.recorderTrack || {}
        };
        if (lastBlob.size > 0) {
          const sizeLabel = lastBlob.size >= 1024 * 1024
            ? (lastBlob.size / 1024 / 1024).toFixed(1) + ' MB'
            : Math.max(1, Math.round(lastBlob.size / 1024)) + ' KB';
          setIdle(finalMessage + ' 文件大小：' + sizeLabel);
        } else {
          setIdle('录制没有生成有效视频数据。请使用最新版 Chrome/Edge，并确保摄像头与 3D 场景持续运行后重试。');
        }
      };
      startedAt = performance.now();
      recorder.start();
      startBtn.disabled = true;
      stopBtn.disabled = false;
      statusEl.textContent = '正在同步录制：摄像头 + 21 点骨架 + 3D 场景 + 识别状态（跟随实时推理帧率，无音频）。';
      window.demo = window.demo || {};
      window.demo.recording = true;
      window.demo.recorderMimeType = recorder.mimeType;
      window.demo.recorderState = recorder.state;
      window.demo.recorderManualCapture = manualFrameCapture;
      window.demo.documentVisibility = document.visibilityState;
      window.demo.documentHasFocus = document.hasFocus();
      window.demo.recorderTrack = captureTrack?.getSettings?.() || {};
      window.demo.recordingFrameCount = 0;
      window.demo.recorderHookCalls = 0;
      renderFrame();
      timer = setInterval(() => {
        timerEl.textContent = formatTime(performance.now() - startedAt);
      }, 200);
      if (video.srcObject) {
        for (const track of video.srcObject.getTracks()) {
          track.addEventListener('ended', () => stopRecording('摄像头已关闭，录制自动停止。'), { once: true });
        }
      }
    } catch (error) {
      if (captureStream) captureStream.getTracks().forEach(track => track.stop());
      captureStream = null;
      setIdle('无法启动录制：' + error.message);
    }
  });

  stopBtn.addEventListener('click', () => stopRecording());
  downloadBtn.addEventListener('click', () => {
    if (!lastBlob) return;
    objectUrl = URL.createObjectURL(lastBlob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = lastName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    statusEl.textContent = '已触发下载：' + lastName;
    setTimeout(() => {
      if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    }, 30000);
  });

  video?.addEventListener('pause', () => {
    if (recorder?.state === 'recording') {
      window.demo = window.demo || {};
      window.demo.recorderVideoPauseEvent = true;
      stopRecording('视频源已暂停，录制自动停止。');
    }
  });
  window.addEventListener('beforeunload', () => {
    if (recorder?.state === 'recording') recorder.stop();
    if (captureStream) captureStream.getTracks().forEach(track => track.stop());
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  });

  setIdle('先开启本地摄像头并启用 3D 交互，再点击“开始同步录制”。');
}
