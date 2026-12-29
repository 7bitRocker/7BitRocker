// 7-Bit Rocker (7bitrocker.com) — Tabs & lightweight progressive enhancements

(function () {
  "use strict";

  // 1. Retro SNES Tab Navigation
  var VALID_TABS = ["home", "download", "gpu", "about", "license", "donate"];
  var TAB_ALIASES = {
    "cloud-gpu": "gpu",
    tiers: "gpu",
    "quality-tiers": "gpu",
    screenshots: "home",
    features: "home",
  };
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll("[data-tab]"));
  var tabPanels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));

  function normalizeTab(raw) {
    var key = String(raw || "").replace(/^#/, "").trim().toLowerCase();
    if (TAB_ALIASES[key]) key = TAB_ALIASES[key];
    return VALID_TABS.indexOf(key) !== -1 ? key : "home";
  }

  function activateTab(rawTab, opts) {
    var options = opts || {};
    var tab = normalizeTab(rawTab);

    tabButtons.forEach(function (btn) {
      var active = btn.getAttribute("data-tab") === tab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
      btn.tabIndex = active ? 0 : -1;
    });

    tabPanels.forEach(function (panel) {
      var active = panel.id === "panel-" + tab;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });

    if (options.updateHash !== false) {
      var targetHash = tab === "home" ? "#home" : "#" + tab;
      if (window.location.hash !== targetHash) {
        if (history && history.pushState) {
          history.pushState(null, "", targetHash);
        } else {
          window.location.hash = targetHash;
        }
      }
    }

    if (options.scrollTop) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  tabButtons.forEach(function (btn, idx) {
    btn.addEventListener("click", function () {
      activateTab(btn.getAttribute("data-tab"), { updateHash: true, scrollTop: true });
    });
    btn.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        var dir = ev.key === "ArrowRight" ? 1 : -1;
        var nextIdx = (idx + dir + tabButtons.length) % tabButtons.length;
        var nextBtn = tabButtons[nextIdx];
        activateTab(nextBtn.getAttribute("data-tab"), { updateHash: true, scrollTop: true });
        nextBtn.focus();
      }
    });
  });

  document.querySelectorAll("[data-open-tab]").forEach(function (el) {
    el.addEventListener("click", function (ev) {
      ev.preventDefault();
      activateTab(el.getAttribute("data-open-tab"), { updateHash: true, scrollTop: true });
    });
  });

  window.addEventListener("hashchange", function () {
    activateTab(window.location.hash, { updateHash: false, scrollTop: true });
  });

  // Initialize active tab from URL hash on page load (default: home)
  activateTab(window.location.hash || "home", { updateHash: false, scrollTop: false });

  // 2. Screenshot Lightbox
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

  // 3. Copy SHA-256 Buttons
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

  // 4. Band Sprite Animation Pause / Play Toggle (respects prefers-reduced-motion)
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

  // 5. Progressive Enhancement: Keep download buttons pointing at the latest GitHub Release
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
      if (exeAsset && exeAsset.browser_download_url) {
        document.querySelectorAll("[data-dl-installer]").forEach(function (btn) {
          btn.href = exeAsset.browser_download_url;
          btn.textContent = "★ DOWNLOAD FOR WINDOWS (" + tag + " INSTALLER) ★";
        });
      }
      if (zipAsset && zipAsset.browser_download_url) {
        document.querySelectorAll("[data-dl-zip]").forEach(function (btn) {
          btn.href = zipAsset.browser_download_url;
          btn.textContent = "PORTABLE ZIP (" + tag + ")";
        });
      }
    })
    .catch(function () {
      // Fail silently; hardcoded v1.0.0 release links always work.
    });
})();
