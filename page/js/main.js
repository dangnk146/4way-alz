const i18n = {
      en: {
        "nav.authors": "Authors",
        "nav.models": "Models",
        "nav.results": "Results",
        "nav.gradcam": "Grad-CAM",
        "hero.badge": "Medical AI · Multi-View MRI",
        "hero.title": "HTFV-Mamba2Attention: Four-stage Alzheimer's Disease Classification with a Mamba2 and Attention Hybrid Model on Multi-View MRI",
        "hero.subtitle": "Multi-view MRI staging with explainable slice visualization",
        "hero.authorsLabel": "Authors",
        "hero.desc": "We present a deep learning pipeline that reads structural brain MRI from multiple orientations to distinguish four Alzheimer's progression stages — from cognitively normal through early and late mild cognitive impairment to Alzheimer's dementia. A hybrid Mamba2–Attention backbone captures long-range brain patterns while a multi-view fusion module combines axial, coronal, and sagittal evidence for more reliable staging.",
        "hero.demo": "View Demo",
        "hero.github": "Source on GitHub",
        "hero.results": "Results",
        "hero.loading": "Loading patient MRI stacks…",
        "hero.viewAxial": "Axial",
        "hero.viewCoronal": "Oblique Coronal",
        "hero.viewSagittal": "Sagittal",
        "hero.stackVertical": "vertical stack",
        "hero.stackDepth": "depth stack",
        "hero.stackHorizontal": "horizontal stack",
        "hero.flipHint": "Gray matter (GM) · 20 slices per view",
        "hero.dragHint": "Drag each block to rotate",
        "hero.goal": "Core goal: show which of the 20 GM slices the model weights most and where within each slice Grad-CAM attention lands — hippocampus and medial temporal lobe.",
        "stage.cn": "Cognitively Normal",
        "stage.emci": "Early MCI",
        "stage.lmci": "Late MCI",
        "stage.ad": "Alzheimer's Dementia",
        "authors.label": "Research Team",
        "authors.title": "Authors & Abstract",
        "authors.sub": "Developed at the University of Information Technology, Vietnam National University – Ho Chi Minh City.",
        "authors.heading": "Authors",
        "authors.corresponding": "Corresponding author",
        "authors.coauthor": "Co-author",
        "authors.affil": "University of Information Technology · Vietnam National University, Ho Chi Minh City, Vietnam",
        "authors.lab": "DS-MED LAB — Data Science & Biomedical Systems",
        "abstract.heading": "Abstract",
        "abstract.text": "Spotting Alzheimer's disease early — especially during the EMCI transition — is clinically valuable yet difficult because brain shrinkage can look similar to normal aging. This work targets four ADNI stages (CN, EMCI, LMCI, AD) using HTFV-Mamba2Attention: Mamba2 blocks model volumetric dependencies while attention highlights subtle biomarkers. Axial, coronal, and sagittal slices are processed jointly. On ADNI test subjects, the system reaches 85.92% accuracy, 85.47% macro F1, and 96.92% macro AUC, indicating strong potential as a screening aid alongside clinical judgment.",
        "models.label": "Architecture",
        "models.title": "Model Overview",
        "models.sub": "Hybrid Temporal Fusion Vision (HTFV) integrates per-view Mamba2Attention encoders with a shared fusion head for stage-level decisions.",
        "models.carouselTitle": "Sub-model components",
        "models.caption1": "End-to-end HTFV-Mamba2Attention pipeline for 4-class AD staging",
        "models.caption2": "Mamba2Attention vision encoder",
        "models.caption3": "Multi-view fusion (MFF) module",
        "models.caption4": "Scan-level Mamba2 processing",
        "models.caption5": "Mamba2 state-space block",
        "results.label": "Evaluation",
        "results.title": "Experimental Results",
        "results.sub": "5-fold cross-validation · 4-class (CN, EMCI, LMCI, AD) · patient-level · ADNI GO/2/3",
        "results.kfoldBadge": "5-Fold CV",
        "results.kfoldHeadline": "Macro-averaged performance (Mean ± SD, %)",
        "results.kfoldNote": "Held-out test (70/15/15): Accuracy 85.92% · Macro F1 85.47% · Macro AUC 96.92% (413 patients)",
        "results.splitTitle": "Dataset split (70 / 15 / 15)",
        "results.splitSub": "Patient-level partition · 2,750 scans · CN, EMCI, LMCI, AD",
        "results.testTitle": "Held-out test set performance (patient-level, 413 subjects)",
        "results.trainPct": "70% Train",
        "results.valPct": "15% Val",
        "results.testPct": "15% Test",
        "results.kfold4Title": "5-fold cross-validation — 4-class",
        "results.kfold4Sub": "CN · EMCI · LMCI · AD · macro-averaged metrics per fold",
        "results.kfoldBinaryTitle": "5-fold cross-validation — EMCI vs LMCI",
        "results.kfoldBinarySub": "Clinically critical boundary · N = 1,260 scans (874 EMCI + 386 LMCI)",
        "results.kfoldFoldWise": "(a) Fold-wise macro-averaged metrics (%)",
        "results.kfoldPerClass": "(b) Per-class metrics aggregated across folds (Mean ± SD, %)",
        "results.cm": "Normalized confusion matrix",
        "results.roc": "ROC curves per class",
        "gradcam.label": "Explainability",
        "gradcam.title": "Grad-CAM Visualizations",
        "gradcam.sub": "Heatmaps highlight hippocampal and medial temporal regions the model relies on when predicting each clinical stage — supporting interpretability for clinical review.",
        "gradcam.emci": "✓ Correct EMCI",
        "gradcam.ad": "✓ Correct AD",
        "gradcam.lmci": "✗ Misclassified LMCI",
        "gradcam.enlarge": "View full-size Grad-CAM image",
        "gradcam.carouselHint": "Swipe or use arrows · click image for full size",
        "table.metric": "Metric",
        "table.class": "Class",
        "table.train": "Train",
        "table.validation": "Validation",
        "table.test": "Test",
        "table.total": "Total",
        "table.macro": "Macro Avg",
        "table.accuracy": "Accuracy",
        "table.precision": "Precision",
        "table.sensitivity": "Sensitivity",
        "table.specificity": "Specificity",
        "table.f1": "F1-score",
        "table.support": "Support",
        "table.fold": "Fold",
        "table.mean": "Mean ± SD",
        "footer.authors": "Authors",
        "footer.results": "Results",
        "footer.copy": "© 2026 University of Information Technology, VNU-HCM. Data from ADNI (adni.loni.usc.edu)."
      },
      vi: {
        "nav.authors": "Tác giả",
        "nav.models": "Mô hình",
        "nav.results": "Kết quả",
        "nav.gradcam": "Grad-CAM",
        "hero.badge": "AI Y tế · MRI đa hướng",
        "hero.title": "HTFV-Mamba2Attention: Phân loại bốn giai đoạn Alzheimer bằng mô hình lai Mamba2–Attention trên MRI đa hướng nhìn",
        "hero.subtitle": "Phân giai đoạn MRI đa hướng với trực quan hóa lát cắt",
        "hero.authorsLabel": "Tác giả",
        "hero.desc": "Chúng tôi xây dựng pipeline học sâu đọc MRI não từ nhiều mặt phẳng (trục, vành, đứng) để phân biệt bốn giai đoạn tiến triển Alzheimer — từ bình thường nhận thức, suy giảm nhận thức nhẹ sớm/muộn đến sa sút trí tuệ. Kiến trúc lai Mamba2–Attention nắm bắt phụ thuộc không gian dài hạn, module fusion đa hướng kết hợp bằng chứng từ ba view giúp phân loại ổn định hơn.",
        "hero.demo": "Xem Demo",
        "hero.github": "Mã nguồn GitHub",
        "hero.results": "Kết quả",
        "hero.loading": "Đang tải stack MRI bệnh nhân…",
        "hero.viewAxial": "Axial (trục)",
        "hero.viewCoronal": "Oblique Coronal (vành)",
        "hero.viewSagittal": "Sagittal (đứng)",
        "hero.stackVertical": "xếp chồng dọc",
        "hero.stackDepth": "xếp chồng chiều sâu",
        "hero.stackHorizontal": "xếp chồng ngang",
        "hero.flipHint": "Gray matter (GM) · 20 lát cắt mỗi hướng",
        "hero.dragHint": "Kéo từng khối để xoay",
        "hero.goal": "Mục tiêu cốt lõi: cho biết mô hình ưu tiên lát GM nào trong 20 lát và AI nhìn vào đâu trong từng lát (Grad-CAM) — hải mã và thái dương trong.",
        "stage.cn": "Bình thường nhận thức",
        "stage.emci": "MCI sớm",
        "stage.lmci": "MCI muộn",
        "stage.ad": "Sa sút Alzheimer",
        "authors.label": "Nhóm nghiên cứu",
        "authors.title": "Tác giả & Tóm tắt",
        "authors.sub": "Phát triển tại Trường Đại học Công nghệ Thông tin, ĐHQG-HCM.",
        "authors.heading": "Tác giả",
        "authors.corresponding": "Tác giả liên hệ",
        "authors.coauthor": "Đồng tác giả",
        "authors.affil": "Trường ĐH CNTT · Đại học Quốc gia TP.HCM, Việt Nam",
        "authors.lab": "DS-MED LAB — Khoa học Dữ liệu & Hệ thống Y sinh",
        "abstract.heading": "Tóm tắt (Abstract)",
        "abstract.text": "Chẩn đoán sớm Alzheimer — đặc biệt ở giai đoạn chuyển tiếp EMCI — có giá trị lâm sàng cao nhưng khó vì teo não dễ trùng với lão hóa bình thường. Nghiên cứu nhắm bốn giai đoạn ADNI (CN, EMCI, LMCI, AD) với HTFV-Mamba2Attention: Mamba2 mô hình hóa phụ thuộc thể tích, attention làm nổi bật biomarker tinh tế. Ba hướng cắt được xử lý đồng thời. Trên tập test ADNI, hệ thống đạt 85,92% accuracy, 85,47% macro F1 và 96,92% macro AUC — hứa hẹn hỗ trợ sàng lọc bên cạnh đánh giá lâm sàng.",
        "models.label": "Kiến trúc",
        "models.title": "Tổng quan mô hình",
        "models.sub": "HTFV (Hybrid Temporal Fusion Vision) kết hợp encoder Mamba2Attention theo từng view với đầu fusion chung cho quyết định phân giai đoạn.",
        "models.carouselTitle": "Các mô hình con",
        "models.caption1": "Pipeline HTFV-Mamba2Attention phân loại 4 giai đoạn AD",
        "models.caption2": "Encoder vision Mamba2Attention",
        "models.caption3": "Module fusion đa hướng (MFF)",
        "models.caption4": "Xử lý Mamba2 theo lượt quét (scan)",
        "models.caption5": "Khối state-space Mamba2",
        "results.label": "Đánh giá",
        "results.title": "Kết quả thực nghiệm",
        "results.sub": "Cross-validation 5-fold · 4 lớp (CN, EMCI, LMCI, AD) · cấp bệnh nhân · ADNI GO/2/3",
        "results.kfoldBadge": "CV 5-fold",
        "results.kfoldHeadline": "Hiệu năng macro trung bình (TB ± SD, %)",
        "results.kfoldNote": "Test giữ lại (70/15/15): Accuracy 85,92% · Macro F1 85,47% · Macro AUC 96,92% (413 bệnh nhân)",
        "results.splitTitle": "Chia dữ liệu (70 / 15 / 15)",
        "results.splitSub": "Phân vùng cấp bệnh nhân · 2.750 lượt quét · CN, EMCI, LMCI, AD",
        "results.testTitle": "Hiệu năng tập test giữ lại (cấp bệnh nhân, 413 đối tượng)",
        "results.trainPct": "70% Train",
        "results.valPct": "15% Val",
        "results.testPct": "15% Test",
        "results.kfold4Title": "Cross-validation 5-fold — 4 lớp",
        "results.kfold4Sub": "CN · EMCI · LMCI · AD · macro trung bình theo fold",
        "results.kfoldBinaryTitle": "Cross-validation 5-fold — EMCI vs LMCI",
        "results.kfoldBinarySub": "Ranh giới lâm sàng khó · N = 1.260 lượt quét (874 EMCI + 386 LMCI)",
        "results.kfoldFoldWise": "(a) Macro theo từng fold (%)",
        "results.kfoldPerClass": "(b) Chỉ số theo lớp gộp các fold (TB ± SD, %)",
        "results.cm": "Ma trận nhầm lẫn chuẩn hóa",
        "results.roc": "Đường cong ROC theo lớp",
        "gradcam.label": "Giải thích mô hình",
        "gradcam.title": "Trực quan hóa Grad-CAM",
        "gradcam.sub": "Bản đồ nhiệt làm nổi bật vùng hải mã và thái dương trong — nơi mô hình dựa vào khi dự đoán từng giai đoạn lâm sàng, hỗ trợ giải thích cho bác sĩ.",
        "gradcam.emci": "✓ EMCI dự đoán đúng",
        "gradcam.ad": "✓ AD dự đoán đúng",
        "gradcam.lmci": "✗ LMCI phân loại sai",
        "gradcam.enlarge": "Xem ảnh Grad-CAM full size",
        "gradcam.carouselHint": "Vuốt hoặc dùng mũi tên · bấm ảnh để xem full size",
        "table.metric": "Chỉ số",
        "table.class": "Lớp",
        "table.train": "Train",
        "table.validation": "Validation",
        "table.test": "Test",
        "table.total": "Tổng",
        "table.macro": "Macro TB",
        "table.accuracy": "Accuracy",
        "table.precision": "Precision",
        "table.sensitivity": "Sensitivity",
        "table.specificity": "Specificity",
        "table.f1": "F1-score",
        "table.support": "Support",
        "table.fold": "Fold",
        "table.mean": "Trung bình ± SD",
        "footer.authors": "Tác giả",
        "footer.results": "Kết quả",
        "footer.copy": "© 2026 Trường ĐH CNTT, ĐHQG-HCM. Dữ liệu từ ADNI (adni.loni.usc.edu)."
      }
    };

    let currentLang = localStorage.getItem("lang") || "en";

    function applyLang(lang) {
      currentLang = lang;
      localStorage.setItem("lang", lang);
      document.documentElement.lang = lang;
      document.querySelectorAll("[data-i18n]").forEach(el => {
        const key = el.getAttribute("data-i18n");
        if (i18n[lang][key]) el.textContent = i18n[lang][key];
      });
      document.querySelectorAll(".lang-btn").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.lang === lang);
      });
      if (window.refreshPatientLabels) window.refreshPatientLabels();
      refreshGradcamAriaLabels();
    }

    function refreshGradcamAriaLabels() {
      document.querySelectorAll(".gradcam-trigger[data-i18n-aria]").forEach(btn => {
        const key = btn.getAttribute("data-i18n-aria");
        if (i18n[currentLang][key]) btn.setAttribute("aria-label", i18n[currentLang][key]);
      });
    }

    document.querySelectorAll(".lang-btn").forEach(btn => {
      btn.addEventListener("click", () => applyLang(btn.dataset.lang));
    });

    function createPlaceholder(alt) {
      const div = document.createElement("div");
      div.className = "img-placeholder";
      div.innerHTML = `
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#6d28d9" stroke-width="1.5">
          <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
          <path d="M21 15l-5-5L5 21"/>
        </svg>
        <span>${alt || "Image"}</span>
        <span style="font-size:0.75rem;opacity:0.7">Add PNG to landingpage/figs/</span>`;
      return div;
    }

    /* ── Lazy images ── */
    function loadLazyImg(img) {
      if (!img || img.getAttribute("data-loaded") === "1") return;
      const src = img.getAttribute("data-src");
      if (!src) return;
      img.setAttribute("data-loaded", "1");
      img.src = src;
      img.removeAttribute("data-src");
    }

    function loadLazyImagesInSlide(slide) {
      if (!slide) return;
      slide.querySelectorAll("img[data-src]").forEach(loadLazyImg);
    }

    function imgSrc(img) {
      return img.src || img.getAttribute("data-src") || "";
    }

    /* ── Carousel (shared) ── */
    function initCarousel({ trackId, dotsId, prevId, nextId, rootId, intervalMs = 4500 }) {
      const track = document.getElementById(trackId);
      const dotsWrap = document.getElementById(dotsId);
      const prevBtn = document.getElementById(prevId);
      const nextBtn = document.getElementById(nextId);
      const carousel = document.getElementById(rootId);
      if (!track || !dotsWrap) return;

      const slides = Array.from(track.children);
      let index = 0;
      let timer = null;
      let carouselVisible = true;

      slides.forEach((_, i) => {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = "carousel-dot" + (i === 0 ? " active" : "");
        dot.setAttribute("aria-label", `Slide ${i + 1}`);
        dot.addEventListener("click", () => goTo(i, true));
        dotsWrap.appendChild(dot);
      });

      const dots = Array.from(dotsWrap.children);

      function update() {
        track.style.transform = `translateX(-${index * 100}%)`;
        dots.forEach((d, i) => d.classList.toggle("active", i === index));
        loadLazyImagesInSlide(slides[index]);
        const nextIdx = (index + 1) % slides.length;
        if (nextIdx !== index) loadLazyImagesInSlide(slides[nextIdx]);
      }

      function goTo(i, pauseAuto = false) {
        index = ((i % slides.length) + slides.length) % slides.length;
        update();
        if (pauseAuto) resetAuto();
      }

      function next() {
        goTo((index + 1) % slides.length);
      }

      function prev() {
        goTo((index - 1 + slides.length) % slides.length);
      }

      function resetAuto() {
        clearInterval(timer);
        if (carouselVisible) timer = setInterval(next, intervalMs);
      }

      if ("IntersectionObserver" in window && carousel) {
        const carouselObs = new IntersectionObserver(entries => {
          carouselVisible = entries[0]?.isIntersecting ?? true;
          if (carouselVisible) resetAuto();
          else clearInterval(timer);
        }, { root: null, rootMargin: "120px", threshold: 0.08 });
        carouselObs.observe(carousel);
      }

      prevBtn?.addEventListener("click", () => prev());
      nextBtn?.addEventListener("click", () => next());

      carousel?.addEventListener("mouseenter", () => clearInterval(timer));
      carousel?.addEventListener("mouseleave", resetAuto);

      let touchStartX = 0;
      carousel?.addEventListener("touchstart", e => {
        touchStartX = e.changedTouches[0].screenX;
      }, { passive: true });
      carousel?.addEventListener("touchend", e => {
        const dx = e.changedTouches[0].screenX - touchStartX;
        if (Math.abs(dx) > 40) dx < 0 ? next() : prev();
        resetAuto();
      }, { passive: true });

      update();
      resetAuto();
    }

    initCarousel({
      rootId: "modelCarousel",
      trackId: "modelTrack",
      dotsId: "modelDots",
      prevId: "modelPrev",
      nextId: "modelNext",
      intervalMs: 4500
    });

    initCarousel({
      rootId: "gradcamCarousel",
      trackId: "gradcamTrack",
      dotsId: "gradcamDots",
      prevId: "gradcamPrev",
      nextId: "gradcamNext",
      intervalMs: 5500
    });

    applyLang(currentLang);

    (function initGradcamLightbox() {
      var triggers = document.querySelectorAll(".gradcam-trigger");
      if (!triggers.length) return;

      var modal = document.createElement("div");
      modal.className = "gradcam-lightbox";
      modal.id = "gradcamLightbox";
      modal.innerHTML =
        '<div class="gradcam-lightbox-backdrop" data-close="1"></div>' +
        '<div class="gradcam-lightbox-dialog" role="dialog" aria-modal="true" aria-labelledby="gradcamLightboxTitle">' +
          '<button type="button" class="gradcam-lightbox-close" data-close="1" aria-label="Close">&times;</button>' +
          '<div class="gradcam-lightbox-header">' +
            '<h3 class="gradcam-lightbox-title" id="gradcamLightboxTitle"></h3>' +
          '</div>' +
          '<div class="gradcam-lightbox-body">' +
            '<img id="gradcamLightboxImg" alt="" />' +
          '</div>' +
        '</div>';
      document.body.appendChild(modal);

      var titleEl = document.getElementById("gradcamLightboxTitle");
      var imgEl = document.getElementById("gradcamLightboxImg");
      var lastFocus = null;

      function closeLightbox() {
        modal.classList.remove("is-open");
        document.body.style.overflow = "";
        if (lastFocus) lastFocus.focus();
      }

      function openLightbox(src, title, alt) {
        if (!src) return;
        lastFocus = document.activeElement;
        titleEl.textContent = title || alt || "Grad-CAM";
        imgEl.src = src;
        imgEl.alt = alt || title || "Grad-CAM";
        modal.classList.add("is-open");
        document.body.style.overflow = "hidden";
        modal.querySelector(".gradcam-lightbox-close").focus();
      }

      triggers.forEach(function (btn) {
        btn.addEventListener("click", function (e) {
          e.stopPropagation();
          var img = btn.querySelector("img");
          if (!img || img.closest(".img-placeholder")) return;
          loadLazyImg(img);
          var src = imgSrc(img);
          if (!src) return;
          var slide = btn.closest(".model-slide");
          var labelEl = slide && slide.querySelector(".gradcam-label");
          openLightbox(src, labelEl ? labelEl.textContent.trim() : img.alt, img.alt);
        });
      });

      modal.addEventListener("click", function (e) {
        if (e.target.getAttribute("data-close") === "1") closeLightbox();
      });

      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape" && modal.classList.contains("is-open")) closeLightbox();
      });
    })();

document.addEventListener("DOMContentLoaded", function () {
  var viewer = document.getElementById("patientViewer");
  var loading = document.getElementById("patient3dLoading");
  if (!viewer || !window.initPatient3D) return;

  function startPatientViewer() {
    if (viewer.getAttribute("data-ready") === "1") return;
    viewer.setAttribute("data-ready", "1");
    window.initPatient3D(viewer, function () {
      if (loading) loading.classList.add("hidden");
    });
  }

  if ("IntersectionObserver" in window) {
    var panel = viewer.closest(".hero-3d-panel") || viewer;
    var obs = new IntersectionObserver(function (entries) {
      if (entries[0] && entries[0].isIntersecting) {
        startPatientViewer();
        obs.disconnect();
      }
    }, { root: null, rootMargin: "200px", threshold: 0.01 });
    obs.observe(panel);
  } else {
    startPatientViewer();
  }
});
