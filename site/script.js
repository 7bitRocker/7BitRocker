// 7-Bit Rocker (7bitrocker.com) — Lightweight progressive enhancements

(function () {
  "use strict";

  // 1. Screenshot Lightbox
  var lightbox = document.getElementById("lightbox");
  var lightboxImg = document.getElementById("lightbox-img");
  var lightboxCaption = document.getElementById("lightbox-caption");
  var lightboxClose = document.getElementById("lightbox-close");

  function openLightbox(src, caption) {
    if (!lightbox || !lightboxImg) return;
    lightboxImg.src = src;
    lightboxImg.alt = caption || "7-Bit Rocker screenshot";
    if (lightboxCaption) lightboxCaption.textContent = caption || "";
    lightbox.classList.add("open");
    lightbox.setAttribute("aria-hidden", "false");
    if (lightboxClose) lightboxClose.focus();
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
    if (lightboxImg) lightboxImg.src = "";
  }

  document.querySelectorAll("[data-lightbox]").forEach(function (card) {
    card.addEventListener("click", function () {
      var img = card.querySelector("img");
      var caption = card.getAttribute("data-caption") || (img ? img.alt : "");
      if (img) openLightbox(img.src, caption);
    });
    card.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        var img = card.querySelector("img");
        var caption = card.getAttribute("data-caption") || (img ? img.alt : "");
        if (img) openLightbox(img.src, caption);
      }
    });
  });

  if (lightboxClose) {
    lightboxClose.addEventListener("click", closeLightbox);
  }
  if (lightbox) {
    lightbox.addEventListener("click", function (ev) {
      if (ev.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && lightbox && lightbox.classList.contains("open")) {
      closeLightbox();
    }
  });

  // 2. Copy SHA-256 Buttons
  document.querySelectorAll("[data-copy-hash]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var value = btn.getAttribute("data-copy-hash") || "";
      var origText = btn.textContent;
      function markCopied() {
        btn.textContent = "COPIED!";
        window.setTimeout(function () {
          btn.textContent = origText;
        }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(markCopied).catch(function () {});
      } else {
        var tmp = document.createElement("textarea");
        tmp.value = value;
        tmp.style.position = "fixed";
        tmp.style.opacity = "0";
        document.body.appendChild(tmp);
        tmp.select();
        try {
          document.execCommand("copy");
          markCopied();
        } catch (err) {
          // Ignore clipboard errors gracefully
        }
        document.body.removeChild(tmp);
      }
    });
  });

  // 3. Band Sprite Animation Pause / Play Toggle (respects prefers-reduced-motion)
  var bandToggle = document.getElementById("band-toggle");
  var bandImgs = Array.prototype.slice.call(document.querySelectorAll("img[data-anim][data-still]"));
  var prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var bandPaused = Boolean(prefersReduced);

  function applyBandState() {
    bandImgs.forEach(function (img) {
      var target = bandPaused ? img.getAttribute("data-still") : img.getAttribute("data-anim");
      if (target && img.getAttribute("src") !== target) {
        img.setAttribute("src", target);
      }
    });
    if (bandToggle) {
      bandToggle.textContent = bandPaused ? "PLAY BAND" : "PAUSE BAND";
      bandToggle.setAttribute("aria-pressed", String(bandPaused));
    }
  }

  if (bandImgs.length > 0) {
    applyBandState();
    if (bandToggle) {
      bandToggle.addEventListener("click", function () {
        bandPaused = !bandPaused;
        applyBandState();
      });
    }
  }

  // 4. Progressive Enhancement: Keep download buttons pointing at the latest GitHub Release
  fetch("https://api.github.com/repos/7bitRocker/7BitRocker/releases/latest", {
    headers: { Accept: "application/vnd.github+json" },
  })
    .then(function (resp) {
      return resp.ok ? resp.json() : null;
    })
    .then(function (data) {
      if (!data || !data.tag_name || !Array.isArray(data.assets)) return;
      var tag = String(data.tag_name);
      var exeAsset = data.assets.find(function (a) {
        return /Setup-.*\.exe$/i.test(a.name || "");
      });
      var zipAsset = data.assets.find(function (a) {
        return /\.zip$/i.test(a.name || "") && !/commercial/i.test(a.name || "");
      });

      var verBadge = document.getElementById("release-version-badge");
      if (verBadge && tag) {
        verBadge.textContent = "LATEST: " + tag;
      }
      var exeBtn = document.getElementById("dl-installer-btn");
      if (exeBtn && exeAsset && exeAsset.browser_download_url) {
        exeBtn.href = exeAsset.browser_download_url;
        exeBtn.textContent = "★ DOWNLOAD FOR WINDOWS (" + tag + " INSTALLER) ★";
      }
      var zipBtn = document.getElementById("dl-zip-btn");
      if (zipBtn && zipAsset && zipAsset.browser_download_url) {
        zipBtn.href = zipAsset.browser_download_url;
        zipBtn.textContent = "PORTABLE ZIP (" + tag + ")";
      }
    })
    .catch(function () {
      // Fail silently; hardcoded v1.0.0 release links always work.
    });
})();
