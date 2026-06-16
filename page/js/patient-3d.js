/* 3 separate GM cube blocks — independent rotation each */
(function () {
  "use strict";

  var SLICE_COUNT = 20;
  var SLICE_SPACING = 6;
  var VIEWS = [
    { key: "axial", folder: "axial", axis: "z", rotY: -35, rotX: 22 },
    { key: "coronal", folder: "oblique_coronal", axis: "y", rotY: -28, rotX: 32 },
    { key: "sagittal", folder: "sagittalAD", axis: "x", rotY: 38, rotX: 24 },
  ];
  var LABELS = {
    en: { axial: "Axial", coronal: "Oblique Coronal", sagittal: "Sagittal" },
    vi: { axial: "Axial (trục)", coronal: "Oblique Coronal (vành)", sagittal: "Sagittal (đứng)" },
  };
  var UI = {
    en: { viewAll: "View all 20 slices", sliceLabel: "Slice" },
    vi: { viewAll: "Xem 20 lát cắt", sliceLabel: "Lát" },
  };

  function uiText(key) {
    var lang = document.documentElement.lang === "vi" ? "vi" : "en";
    return UI[lang][key];
  }

  function padSlice(n) {
    return String(n).padStart(2, "0");
  }

  function colLabel(key) {
    var lang = document.documentElement.lang === "vi" ? "vi" : "en";
    return LABELS[lang][key];
  }

  function loadImg(img) {
    var src = img.getAttribute("data-src");
    if (!src || img.getAttribute("data-loaded") === "1") return;
    img.setAttribute("data-loaded", "1");
    img.src = src;
    img.removeAttribute("data-src");
  }

  function loadSliceBatch(imgs, start, count) {
    for (var i = start; i < start + count && i < imgs.length; i++) {
      loadImg(imgs[i]);
    }
  }

  function scheduleRemainingSlices(imgs, startIndex) {
    var idx = startIndex;
    function step() {
      if (idx >= imgs.length) return;
      loadSliceBatch(imgs, idx, 4);
      idx += 4;
      if (idx < imgs.length) {
        if (window.requestIdleCallback) {
          requestIdleCallback(step, { timeout: 1200 });
        } else {
          setTimeout(step, 48);
        }
      }
    }
    step();
  }

  function createSlice(gmPath, offsetPx, eager) {
    var layer = document.createElement("div");
    layer.className = "slice-layer";
    layer.style.setProperty("--offset", offsetPx);
    if (eager) {
      layer.innerHTML = '<img src="' + gmPath + '" alt="" draggable="false" decoding="async">';
    } else {
      layer.innerHTML = '<img data-src="' + gmPath + '" alt="" draggable="false" decoding="async">';
    }
    return layer;
  }

  var modalEl = null;

  function ensureModal() {
    if (modalEl) return modalEl;

    modalEl = document.createElement("div");
    modalEl.className = "slice-modal";
    modalEl.id = "sliceModal";
    modalEl.innerHTML =
      '<div class="slice-modal-backdrop" data-close="1"></div>' +
      '<div class="slice-modal-dialog" role="dialog" aria-modal="true">' +
        '<button type="button" class="slice-modal-close" data-close="1" aria-label="Close">&times;</button>' +
        '<h3 class="slice-modal-title" id="sliceModalTitle"></h3>' +
        '<div class="slice-modal-grid" id="sliceModalGrid"></div>' +
      "</div>";
    document.body.appendChild(modalEl);

    modalEl.addEventListener("click", function (e) {
      if (e.target.getAttribute("data-close") === "1") closeSliceModal();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && modalEl.classList.contains("is-open")) closeSliceModal();
    });

    return modalEl;
  }

  function openSliceModal(view) {
    var modal = ensureModal();
    var title = document.getElementById("sliceModalTitle");
    var grid = document.getElementById("sliceModalGrid");

    title.textContent = colLabel(view.key) + " — GM (20 " + uiText("sliceLabel").toLowerCase() + ")";
    grid.innerHTML = "";

    for (var i = 0; i < SLICE_COUNT; i++) {
      var gm = "./patient/" + view.folder + "/" + padSlice(i) + "_gm.png";
      var cell = document.createElement("figure");
      cell.className = "slice-modal-cell";
      cell.innerHTML =
        '<img src="' + gm + '" alt="' + padSlice(i) + '" loading="lazy">' +
        '<figcaption>' + uiText("sliceLabel") + " " + padSlice(i) + "</figcaption>";
      grid.appendChild(cell);
    }

    modal.classList.add("is-open");
    document.body.style.overflow = "hidden";
  }

  function closeSliceModal() {
    if (!modalEl) return;
    modalEl.classList.remove("is-open");
    document.body.style.overflow = "";
  }

  function attachCubeControls(viewport, scene, initRotX, initRotY) {
    var rotY = initRotY;
    var rotX = initRotX;
    var rotYMin = initRotY - 42;
    var rotYMax = initRotY + 42;
    var rotXMin = 14;
    var rotXMax = 38;
    var dragging = false;
    var lastX = 0;
    var lastY = 0;
    var autoSpin = true;
    var spinDir = 1;

    function clampRotation() {
      rotX = Math.max(rotXMin, Math.min(rotXMax, rotX));
      rotY = Math.max(rotYMin, Math.min(rotYMax, rotY));
    }

    function applyTransform() {
      clampRotation();
      scene.style.transform = "rotateX(" + rotX + "deg) rotateY(" + rotY + "deg)";
    }
    applyTransform();

    viewport.addEventListener("pointerdown", function (e) {
      dragging = true;
      autoSpin = false;
      lastX = e.clientX;
      lastY = e.clientY;
      viewport.setPointerCapture(e.pointerId);
    });
    viewport.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      rotY += (e.clientX - lastX) * 0.4;
      rotX -= (e.clientY - lastY) * 0.3;
      lastX = e.clientX;
      lastY = e.clientY;
      applyTransform();
    });
    viewport.addEventListener("pointerup", function () {
      dragging = false;
      setTimeout(function () { autoSpin = true; }, 2200);
    });

    var visible = true;
    if ("IntersectionObserver" in window) {
      var spinObs = new IntersectionObserver(function (entries) {
        visible = entries[0] && entries[0].isIntersecting;
      }, { root: null, rootMargin: "80px", threshold: 0.05 });
      spinObs.observe(viewport);
    }

    function spin() {
      if (visible && autoSpin && !dragging) {
        rotY += 0.035 * spinDir;
        if (rotY >= rotYMax) spinDir = -1;
        if (rotY <= rotYMin) spinDir = 1;
        applyTransform();
      }
      requestAnimationFrame(spin);
    }
    spin();
  }

  function buildColumn(view) {
    var col = document.createElement("div");
    col.className = "patient-block";

    var label = document.createElement("div");
    label.className = "patient-col-label";
    label.setAttribute("data-col-key", view.key);
    label.textContent = colLabel(view.key);
    col.appendChild(label);

    var viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.className = "view-slices-btn";
    viewBtn.textContent = uiText("viewAll");
    viewBtn.addEventListener("click", function () {
      openSliceModal(view);
    });
    col.appendChild(viewBtn);

    var viewport = document.createElement("div");
    viewport.className = "cube-viewport";

    var scene = document.createElement("div");
    scene.className = "cube-scene";

    var cube = document.createElement("div");
    cube.className = "patient-cube";

    var stack = document.createElement("div");
    stack.className = "patient-stack stack-axis-" + view.axis;

    var center = (SLICE_COUNT - 1) / 2;
    var pendingImgs = [];
    for (var i = 0; i < SLICE_COUNT; i++) {
      var gm = "./patient/" + view.folder + "/" + padSlice(i) + "_gm.png";
      var eager = i >= 7 && i <= 12;
      var layer = createSlice(gm, (i - center) * SLICE_SPACING, eager);
      stack.appendChild(layer);
      var img = layer.querySelector("img");
      if (img && img.getAttribute("data-src")) pendingImgs.push(img);
    }
    if (pendingImgs.length) scheduleRemainingSlices(pendingImgs, 0);

    cube.appendChild(stack);
    scene.appendChild(cube);
    viewport.appendChild(scene);
    col.appendChild(viewport);

    attachCubeControls(viewport, scene, view.rotX, view.rotY);
    return col;
  }

  function initPatient3D(container, onReady) {
    container.innerHTML = "";

    var board = document.createElement("div");
    board.className = "patient-board";

    for (var v = 0; v < VIEWS.length; v++) {
      board.appendChild(buildColumn(VIEWS[v]));
    }
    container.appendChild(board);

    if (onReady) onReady();
  }

  window.initPatient3D = initPatient3D;
  window.refreshPatientLabels = function () {
    document.querySelectorAll("[data-col-key]").forEach(function (el) {
      el.textContent = colLabel(el.getAttribute("data-col-key"));
    });
    document.querySelectorAll(".view-slices-btn").forEach(function (btn) {
      btn.textContent = uiText("viewAll");
    });
  };
})();
