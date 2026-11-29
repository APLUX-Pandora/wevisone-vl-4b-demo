(() => {
  const form = document.getElementById("request");
  const taskInput = document.getElementById("task");
  const fileInput = document.getElementById("image");
  const dropzone = document.getElementById("dropzone");
  const clearBtn = document.getElementById("clear-btn");
  const taskBtns = Array.from(document.querySelectorAll(".task-btn"));
  const inputPaneTitle = document.getElementById("input-pane-title");
  const sampleThumb = document.getElementById("sample-thumb");
  const sampleCaption = document.getElementById("sample-caption");
  const samplePreviewPrompt = document.getElementById("sample-preview-prompt");
  const useSampleBtn = document.getElementById("use-sample-btn");
  const descriptionLabel = document.getElementById("description-label");
  const descriptionInput = document.getElementById("description");
  const boxFields = document.getElementById("box-fields");
  const boxInputs = {
    left: form.elements.left,
    top: form.elements.top,
    right: form.elements.right,
    bottom: form.elements.bottom,
  };
  const runBtn = document.getElementById("run");

  const inputPlaceholder = document.getElementById("input-placeholder");
  const inputCanvasWrap = document.getElementById("input-canvas-wrap");
  const inputPreview = document.getElementById("input-preview");
  const boxOverlay = document.getElementById("box-overlay");
  const boxCtx = boxOverlay.getContext("2d");
  const fileInfo = document.getElementById("file-info");
  const boxHint = document.getElementById("box-hint");

  const outputTitle = document.getElementById("output-title");
  const outputTag = document.getElementById("output-tag");
  const outputPlaceholder = document.getElementById("output-placeholder");
  const canvas = document.getElementById("preview");
  const ctx = canvas.getContext("2d");
  const resultPanel = document.getElementById("result-panel");
  const summaryHeadline = document.getElementById("summary-headline");
  const summarySub = document.getElementById("summary-sub");
  const summaryItems = document.getElementById("summary-items");
  const rawJsonDetails = document.getElementById("raw-json-details");
  const details = document.getElementById("coordinates");
  const outputInfo = document.getElementById("output-info");
  const outputResolution = document.getElementById("output-resolution");
  const download = document.getElementById("download");
  const cutout = document.getElementById("cutout");

  const statusEl = document.getElementById("status");
  const indicatorEl = document.getElementById("indicator");
  const connectionEl = document.getElementById("connection");
  const progressEl = document.getElementById("progress");

  const mVitMs = document.getElementById("m-vit-ms");
  const mTtftMs = document.getElementById("m-ttft-ms");
  const mPrefillTps = document.getElementById("m-prefill-tps");
  const mDecodeTps = document.getElementById("m-decode-tps");
  const mTotalMs = document.getElementById("m-total-ms");

  const INITIAL_STATUS = "Choose a task, load the sample or upload an image, then click Run inference.";

  let busy = false;
  let requestSeq = 0;
  let original = null;
  let selectedFile = null;
  let previewUrl = null;
  let activeBtn = taskBtns[0] || null;
  const sampleCache = new Map();

  // Interactive box drawing state (in original image pixel coordinates)
  let dragStart = null;
  let currentBox = null;

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const photo = new Image();
      photo.onload = () => resolve(photo);
      photo.onerror = () => reject(new Error("Could not display that image."));
      photo.src = src;
    });
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setStatus(text, isError = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle("error", isError);
  }

  function isBoxTask() {
    return Boolean(activeBtn && activeBtn.dataset.needsBox === "true");
  }

  function hasClearableState() {
    const hasImage = Boolean(original && selectedFile);
    const hasDescription = descriptionInput.value.trim().length > 0;
    const hasBox = Object.values(boxInputs).some((inp) => inp.value.trim().length > 0);
    const hasResult = !resultPanel.hidden || !canvas.hidden;
    return hasImage || hasDescription || hasBox || hasResult;
  }

  function updateControls() {
    const hasImage = Boolean(original && selectedFile);
    const needsBox = isBoxTask();
    runBtn.disabled = busy || !hasImage;
    clearBtn.disabled = busy || !hasClearableState();
    useSampleBtn.disabled = busy;
    fileInput.disabled = busy;
    dropzone.classList.toggle("disabled", busy);
    descriptionInput.disabled = busy;
    taskBtns.forEach((btn) => {
      btn.disabled = busy;
    });
    boxFields.hidden = !needsBox;
    boxFields.disabled = busy || !needsBox;
    boxOverlay.hidden = !needsBox || !hasImage;
    boxHint.hidden = !needsBox || !hasImage;
    if (needsBox && hasImage) {
      syncOverlaySize();
      drawBoxOverlay();
    }
  }

  function setBusy(state, message) {
    busy = state;
    document.body.classList.toggle("busy", state);
    progressEl.classList.toggle("active", state);
    indicatorEl.className = state ? "dot busy" : "dot ready";
    connectionEl.textContent = state ? "Running" : "Ready";
    if (message) setStatus(message, false);
    updateControls();
  }

  function clearMetrics() {
    mVitMs.textContent = "—";
    mTtftMs.textContent = "—";
    mPrefillTps.textContent = "—";
    mDecodeTps.textContent = "—";
    mTotalMs.textContent = "—";
  }

  function clearResult() {
    outputTitle.textContent = "Inference result";
    outputPlaceholder.hidden = false;
    canvas.hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    resultPanel.hidden = true;
    summaryHeadline.textContent = "Summary";
    summarySub.textContent = "";
    summaryItems.innerHTML = "";
    rawJsonDetails.open = false;
    details.textContent = "";
    download.hidden = true;
    download.removeAttribute("href");
    cutout.hidden = true;
    cutout.removeAttribute("href");
    outputInfo.textContent = "Waiting for input";
    outputResolution.textContent = "—";
    clearMetrics();
  }

  function setBoxInputs(box) {
    if (!box) {
      boxInputs.left.value = "";
      boxInputs.top.value = "";
      boxInputs.right.value = "";
      boxInputs.bottom.value = "";
      currentBox = null;
      boxCtx.clearRect(0, 0, boxOverlay.width, boxOverlay.height);
      drawBoxOverlay();
      return;
    }
    const [l, t, r, b] = box.map((v) => Math.round(v));
    currentBox = [l, t, r, b];
    boxInputs.left.value = String(l);
    boxInputs.top.value = String(t);
    boxInputs.right.value = String(r);
    boxInputs.bottom.value = String(b);
    drawBoxOverlay();
  }

  function readBoxFromInputs() {
    const vals = [
      Number(boxInputs.left.value),
      Number(boxInputs.top.value),
      Number(boxInputs.right.value),
      Number(boxInputs.bottom.value),
    ];
    if (vals.every((v) => Number.isFinite(v)) && vals[2] > vals[0] && vals[3] > vals[1]) {
      return vals;
    }
    return null;
  }

  function syncOverlaySize() {
    if (!original || !inputPreview.clientWidth || !inputPreview.clientHeight) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(inputPreview.clientWidth * dpr);
    const h = Math.round(inputPreview.clientHeight * dpr);
    if (boxOverlay.width !== w || boxOverlay.height !== h) {
      boxOverlay.width = w;
      boxOverlay.height = h;
    }
  }

  function drawBoxOverlay() {
    if (!isBoxTask() || !original || boxOverlay.hidden) return;
    syncOverlaySize();
    boxCtx.clearRect(0, 0, boxOverlay.width, boxOverlay.height);
    if (!currentBox) return;
    const [l, t, r, b] = currentBox;
    const sx = boxOverlay.width / original.naturalWidth;
    const sy = boxOverlay.height / original.naturalHeight;
    const x = l * sx;
    const y = t * sy;
    const w = (r - l) * sx;
    const h = (b - t) * sy;
    if (w <= 0 || h <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    boxCtx.save();
    boxCtx.fillStyle = "rgba(94, 80, 216, 0.16)";
    boxCtx.fillRect(x, y, w, h);
    boxCtx.strokeStyle = "#5e50d8";
    boxCtx.lineWidth = Math.max(2, 2 * dpr);
    boxCtx.strokeRect(x, y, w, h);

    // Corner handles
    const handle = 4 * dpr;
    boxCtx.fillStyle = "#ffffff";
    [
      [x, y],
      [x + w, y],
      [x, y + h],
      [x + w, y + h],
    ].forEach(([cx, cy]) => {
      boxCtx.fillRect(cx - handle / 2, cy - handle / 2, handle, handle);
      boxCtx.strokeRect(cx - handle / 2, cy - handle / 2, handle, handle);
    });
    boxCtx.restore();
  }

  function pointerToImageCoords(event) {
    const rect = boxOverlay.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    return [
      Math.round(rx * original.naturalWidth),
      Math.round(ry * original.naturalHeight),
    ];
  }

  boxOverlay.addEventListener("pointerdown", (event) => {
    if (busy || !isBoxTask() || !original) return;
    event.preventDefault();
    boxOverlay.setPointerCapture(event.pointerId);
    dragStart = pointerToImageCoords(event);
  });

  boxOverlay.addEventListener("pointermove", (event) => {
    if (!dragStart || !original) return;
    const [x, y] = pointerToImageCoords(event);
    const l = Math.min(dragStart[0], x);
    const t = Math.min(dragStart[1], y);
    const r = Math.max(dragStart[0], x);
    const b = Math.max(dragStart[1], y);
    if (r > l && b > t) {
      setBoxInputs([l, t, r, b]);
    }
  });

  function finishDrag(event) {
    if (!dragStart) return;
    if (boxOverlay.hasPointerCapture(event.pointerId)) {
      boxOverlay.releasePointerCapture(event.pointerId);
    }
    dragStart = null;
  }

  boxOverlay.addEventListener("pointerup", finishDrag);
  boxOverlay.addEventListener("pointercancel", finishDrag);

  descriptionInput.addEventListener("input", () => {
    updateControls();
  });

  Object.values(boxInputs).forEach((input) => {
    input.addEventListener("input", () => {
      currentBox = readBoxFromInputs();
      drawBoxOverlay();
      updateControls();
    });
  });

  window.addEventListener("resize", () => {
    if (isBoxTask() && original) {
      syncOverlaySize();
      drawBoxOverlay();
    }
  });

  function resetWorkspace() {
    requestSeq += 1;
    dragStart = null;
    clearResult();
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    original = null;
    selectedFile = null;
    inputPreview.hidden = true;
    inputPreview.removeAttribute("src");
    inputCanvasWrap.hidden = true;
    inputPlaceholder.hidden = false;
    fileInfo.textContent = "No image loaded";
    fileInput.value = "";
    descriptionInput.value = "";
    setBoxInputs(null);
    setStatus(INITIAL_STATUS);
    updateControls();
  }

  function selectTask(btn) {
    activeBtn = btn;
    taskBtns.forEach((b) => {
      const isCurrent = b === btn;
      b.classList.toggle("active", isCurrent);
      b.setAttribute("aria-selected", isCurrent ? "true" : "false");
    });
    taskInput.value = btn.dataset.task;
    inputPaneTitle.textContent = btn.dataset.label;
    outputTag.textContent = btn.dataset.tag;
    descriptionLabel.textContent = btn.dataset.inputLabel;
    descriptionInput.placeholder = btn.dataset.inputPlaceholder;

    sampleThumb.src = btn.dataset.sampleUrl;
    sampleThumb.alt = `${btn.dataset.label} sample`;
    sampleCaption.textContent = btn.dataset.sampleCaption;
    samplePreviewPrompt.textContent = `Sample: "${btn.dataset.samplePrompt}"`;

    resetWorkspace();
  }

  async function setSelectedImage(file, statusMessage) {
    if (!file) {
      resetWorkspace();
      return;
    }
    const seq = ++requestSeq;
    clearResult();
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    try {
      const url = URL.createObjectURL(file);
      const photo = await loadImage(url);
      if (seq !== requestSeq) {
        URL.revokeObjectURL(url);
        return;
      }
      previewUrl = url;
      original = photo;
      selectedFile = file;
      inputPreview.src = url;
      inputPreview.hidden = false;
      inputCanvasWrap.hidden = false;
      inputPlaceholder.hidden = true;
      fileInfo.textContent = `${file.name} · ${photo.naturalWidth} × ${photo.naturalHeight} · ${formatBytes(file.size)}`;
      setStatus(statusMessage || "Image loaded. Click Run inference when ready.");
      updateControls();
      requestAnimationFrame(() => {
        if (seq === requestSeq && isBoxTask()) {
          syncOverlaySize();
          drawBoxOverlay();
        }
      });
    } catch (error) {
      if (seq !== requestSeq) return;
      setStatus(error.message || "Could not load that image.", true);
    }
  }

  async function loadCurrentTaskSample() {
    if (busy || !activeBtn) return;
    const taskBtn = activeBtn;
    const taskId = taskBtn.dataset.task;
    const sampleUrl = taskBtn.dataset.sampleUrl;
    const seq = requestSeq;
    try {
      let file = sampleCache.get(taskId);
      if (!file) {
        const resp = await fetch(sampleUrl);
        if (!resp.ok) throw new Error("Could not fetch the sample image.");
        const blob = await resp.blob();
        const ext = blob.type === "image/png" ? "png" : "jpg";
        file = new File([blob], `${taskId}-sample.${ext}`, { type: blob.type || "image/jpeg" });
        sampleCache.set(taskId, file);
      }
      if (activeBtn !== taskBtn || seq !== requestSeq) return;
      descriptionInput.value = taskBtn.dataset.samplePrompt || "";
      await setSelectedImage(file, `${taskBtn.dataset.label} sample ready. Click Run inference to start.`);
      if (activeBtn !== taskBtn || selectedFile !== file) return;
      if (taskBtn.dataset.sampleBox) {
        const coords = taskBtn.dataset.sampleBox.split(",").map(Number);
        setBoxInputs(coords);
      } else {
        setBoxInputs(null);
      }
    } catch (error) {
      if (activeBtn !== taskBtn) return;
      setStatus(error.message || "Could not load the sample image.", true);
    }
  }

  function drawGeometry(result) {
    const boxes = result.boxes || (result.box ? [result.box] : []);
    const points = result.points || (result.point ? [result.point] : []);
    const lineWidth = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 180));
    const fontSize = Math.max(12, Math.round(Math.min(canvas.width, canvas.height) / 30));

    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = "#5e50d8";
    ctx.fillStyle = "rgba(94, 80, 216, 0.14)";
    ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;

    boxes.forEach(([x0, y0, x1, y1], idx) => {
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      const tag = `#${idx + 1}`;
      const tw = ctx.measureText(tag).width + 8;
      const th = fontSize + 4;
      const ty = Math.max(0, y0 - th);
      ctx.fillStyle = "#5e50d8";
      ctx.fillRect(x0, ty, tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, x0 + 4, ty + fontSize);
      ctx.fillStyle = "rgba(94, 80, 216, 0.14)";
    });

    const radius = Math.max(5, Math.round(Math.min(canvas.width, canvas.height) / 70));
    points.forEach(([x, y], idx) => {
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = "#5e50d8";
      ctx.fill();
      ctx.lineWidth = Math.max(2, Math.round(radius / 2.5));
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      const tag = `#${idx + 1}`;
      ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;
      ctx.fillStyle = "#23243b";
      ctx.fillText(tag, x + radius + 3, y + fontSize / 3);
    });

    return boxes.length + points.length;
  }

  async function drawOpacity(encoded, segment, width, height) {
    const src = `data:image/png;base64,${encoded}`;
    const maskImg = await loadImage(src);

    const overlay = document.createElement("canvas");
    overlay.width = width;
    overlay.height = height;
    const octx = overlay.getContext("2d");
    octx.drawImage(maskImg, 0, 0, width, height);
    const frame = octx.getImageData(0, 0, width, height);
    const data = frame.data;
    for (let i = 0; i < data.length; i += 4) {
      const alpha = data[i];
      if (segment) {
        data[i] = 94;
        data[i + 1] = 80;
        data[i + 2] = 216;
        data[i + 3] = Math.round(alpha * 0.52);
      } else {
        data[i] = 255;
        data[i + 1] = 255;
        data[i + 2] = 255;
        data[i + 3] = alpha;
      }
    }
    octx.putImageData(frame, 0, 0);

    if (segment) {
      ctx.drawImage(overlay, 0, 0);
      download.textContent = "Download mask";
      download.download = "segmentation.png";
    } else {
      ctx.globalCompositeOperation = "destination-in";
      ctx.drawImage(overlay, 0, 0);
      ctx.globalCompositeOperation = "source-over";
      cutout.href = canvas.toDataURL("image/png");
      cutout.hidden = false;
      download.textContent = "Download alpha";
      download.download = "alpha.png";
    }
    download.href = src;
    download.hidden = false;
  }

  function renderSummary(task, result, hasOpacity) {
    summaryItems.innerHTML = "";
    const addChip = (text) => {
      const chip = document.createElement("span");
      chip.className = "coord-chip";
      chip.textContent = text;
      summaryItems.appendChild(chip);
    };
    const fmtBox = (b) => `[${b.map((v) => Math.round(v)).join(", ")}]`;
    const fmtPt = (p) => `(${p.map((v) => Math.round(v)).join(", ")})`;

    if (hasOpacity) {
      summaryHeadline.textContent = task === "segment" ? "Segmentation mask ready" : "Alpha matte & cutout ready";
      summarySub.textContent = result.box ? "Target region (px)" : "";
      if (result.box) {
        addChip(`Box ${fmtBox(result.box)}`);
      }
      return summaryHeadline.textContent;
    }

    if (Array.isArray(result.boxes)) {
      const n = result.count != null ? result.count : result.boxes.length;
      summaryHeadline.textContent = task === "count_boxes"
        ? `Count: ${n}`
        : n === 0 ? "No boxes found" : `${n} box${n === 1 ? "" : "es"} found`;
      summarySub.textContent = n > 0 ? "Coordinates [L, T, R, B] px" : "";
      result.boxes.forEach((b, i) => addChip(`#${i + 1} ${fmtBox(b)}`));
      return summaryHeadline.textContent;
    }

    if (Array.isArray(result.points)) {
      const n = result.count != null ? result.count : result.points.length;
      summaryHeadline.textContent = `Count: ${n}`;
      summarySub.textContent = n > 0 ? "Coordinates (x, y) px" : "";
      result.points.forEach((p, i) => addChip(`#${i + 1} ${fmtPt(p)}`));
      return summaryHeadline.textContent;
    }

    if ("box" in result) {
      if (result.box) {
        summaryHeadline.textContent = "1 target box found";
        summarySub.textContent = "Coordinates [L, T, R, B] px";
        addChip(fmtBox(result.box));
        return "1 target box found";
      }
      summaryHeadline.textContent = "No target found";
      summarySub.textContent = "";
      return "No target found";
    }

    if ("point" in result) {
      if (result.point) {
        summaryHeadline.textContent = "1 target point found";
        summarySub.textContent = "Coordinates (x, y) px";
        addChip(fmtPt(result.point));
        return "1 target point found";
      }
      summaryHeadline.textContent = "No target found";
      summarySub.textContent = "";
      return "No target found";
    }

    summaryHeadline.textContent = "Completed";
    summarySub.textContent = "";
    return "Completed";
  }

  function renderMetrics(metrics) {
    mVitMs.textContent = metrics && metrics.vit_ms != null ? `${metrics.vit_ms.toFixed(1)} ms` : "—";
    mTtftMs.textContent = metrics && metrics.llm_ttft_ms != null ? `${metrics.llm_ttft_ms.toFixed(1)} ms` : "—";
    mPrefillTps.textContent = metrics && metrics.prefill_tps != null ? `${metrics.prefill_tps.toFixed(1)} tok/s` : "—";
    mDecodeTps.textContent = metrics && metrics.decode_tps != null ? `${metrics.decode_tps.toFixed(1)} tok/s` : "—";
    mTotalMs.textContent = metrics && metrics.total_ms != null ? `${metrics.total_ms.toFixed(1)} ms` : "—";
  }

  async function runInference() {
    if (busy || !original || !selectedFile) return;
    if (!descriptionInput.value.trim()) {
      setStatus(`Enter a ${descriptionLabel.textContent.toLowerCase()} before running inference.`, true);
      descriptionInput.focus();
      return;
    }
    if (isBoxTask() && !readBoxFromInputs()) {
      setStatus("Draw a bounding box on the image or enter valid L, T, R, B coordinates.", true);
      return;
    }

    const seq = ++requestSeq;
    const selectedTask = taskInput.value;
    const selectedLabel = activeBtn ? activeBtn.dataset.label : selectedTask;
    const data = new FormData(form);
    data.set("image", selectedFile, selectedFile.name || "input.png");

    clearResult();
    setBusy(true, `Running ${selectedLabel.toLowerCase()} on NPU…`);
    try {
      const response = await fetch("/infer", { method: "POST", body: data });
      const body = await response.json().catch(() => ({ error: "Unexpected response from server." }));
      if (seq !== requestSeq) return;
      if (!response.ok) {
        setStatus(body.error || "Inference failed.", true);
        return;
      }

      canvas.width = original.naturalWidth;
      canvas.height = original.naturalHeight;
      ctx.drawImage(original, 0, 0);

      const { opacity, ...result } = body.result;
      if (opacity) {
        await drawOpacity(opacity, selectedTask === "segment", body.width, body.height);
      } else {
        drawGeometry(result);
      }

      canvas.hidden = false;
      outputPlaceholder.hidden = true;
      outputTitle.textContent = selectedLabel;
      outputResolution.textContent = `${body.width} × ${body.height}`;

      const summaryText = renderSummary(selectedTask, result, Boolean(opacity));
      outputInfo.textContent = summaryText;

      details.textContent = JSON.stringify(result, null, 2);
      rawJsonDetails.open = false;
      resultPanel.hidden = false;

      renderMetrics(body.metrics);
      const totalStr = body.metrics && body.metrics.total_ms != null ? `${body.metrics.total_ms.toFixed(1)} ms` : "done";
      setStatus(`${summaryText} · model time ${totalStr}.`);
    } catch (_error) {
      if (seq !== requestSeq) return;
      setStatus("Network error while communicating with the demo server.", true);
    } finally {
      setBusy(false);
    }
  }

  taskBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!busy && btn !== activeBtn) selectTask(btn);
    });
  });

  useSampleBtn.addEventListener("click", () => {
    loadCurrentTaskSample();
  });

  fileInput.addEventListener("change", () => {
    if (busy) {
      fileInput.value = "";
      return;
    }
    const file = fileInput.files && fileInput.files[0];
    if (file) {
      setSelectedImage(file, "Custom image loaded. Edit the input if needed, then click Run inference.");
    }
  });

  clearBtn.addEventListener("click", () => {
    if (!busy) resetWorkspace();
  });

  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (!busy) dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
    if (busy) return;
    const files = Array.from(event.dataTransfer.files || []);
    if (files.length) {
      setSelectedImage(files[0], "Custom image loaded. Edit the input if needed, then click Run inference.");
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runInference();
  });

  runBtn.addEventListener("click", () => {
    runInference();
  });

  if (activeBtn) {
    selectTask(activeBtn);
  }
})();
