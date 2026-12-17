(() => {
  "use strict";

  const header = document.querySelector("[data-header]");
  const navToggle = document.querySelector(".nav-toggle");
  const siteNav = document.querySelector("#site-nav");

  const updateHeader = () => {
    if (header) header.classList.toggle("is-scrolled", window.scrollY > 12);
  };
  updateHeader();
  window.addEventListener("scroll", updateHeader, { passive: true });

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pageMotion = document.querySelector(".page-motion");
  const motionVideo = pageMotion?.querySelector("video");

  if (pageMotion) {
    const supportsVp9 =
      motionVideo instanceof HTMLVideoElement &&
      motionVideo.canPlayType('video/webm; codecs="vp9"') !== "";
    if (reducedMotion || !supportsVp9) {
      pageMotion.remove();
    } else {
      motionVideo.play().catch(() => {});
    }
  }

  document.querySelectorAll("[data-loop-video]").forEach((video) => {
    if (!(video instanceof HTMLVideoElement)) return;
    if (reducedMotion) video.pause();
    else video.play().catch(() => {});
  });

  const closeNav = () => {
    document.body.classList.remove("nav-open");
    navToggle?.setAttribute("aria-expanded", "false");
  };

  navToggle?.addEventListener("click", () => {
    const isOpen = document.body.classList.toggle("nav-open");
    navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  siteNav?.addEventListener("click", (event) => {
    if (event.target.closest("a")) closeNav();
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeNav();
  });

  const heroVideo = document.querySelector("[data-hero-video]");
  const videoPlay = document.querySelector("[data-video-play]");

  videoPlay?.addEventListener("click", async () => {
    if (!(heroVideo instanceof HTMLVideoElement)) return;
    videoPlay.hidden = true;
    try {
      await heroVideo.play();
    } catch {
      videoPlay.hidden = false;
    }
  });

  heroVideo?.addEventListener("play", () => {
    if (videoPlay) videoPlay.hidden = true;
  });

  heroVideo?.addEventListener("ended", () => {
    if (!(heroVideo instanceof HTMLVideoElement)) return;
    heroVideo.currentTime = 0;
    if (videoPlay) videoPlay.hidden = false;
  });

  const sectionLinks = [...document.querySelectorAll('.site-nav a[href^="#"]')];
  const sections = sectionLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (!visible) return;

        sectionLinks.forEach((link) => {
          link.classList.toggle("is-active", link.getAttribute("href") === `#${visible.target.id}`);
        });
      },
      { rootMargin: "-28% 0px -58% 0px", threshold: [0.12, 0.35, 0.65] }
    );
    sections.forEach((section) => observer.observe(section));
  }

  const activatePanel = (buttons, panels, activeKey, buttonAttr, panelAttr) => {
    buttons.forEach((button) => {
      const active = button.dataset[buttonAttr] === activeKey;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    panels.forEach((panel) => {
      const active = panel.dataset[panelAttr] === activeKey;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });
  };

  const resultButtons = [...document.querySelectorAll("[data-result-tab]")];
  const resultPanels = [...document.querySelectorAll("[data-result-panel]")];
  resultButtons.forEach((button) => {
    button.addEventListener("click", () => {
      activatePanel(resultButtons, resultPanels, button.dataset.resultTab, "resultTab", "resultPanel");
    });
  });

  const dialog = document.querySelector("#image-dialog");
  const dialogImage = document.querySelector("#dialog-image");
  const dialogCaption = document.querySelector("#dialog-caption");

  document.querySelectorAll("[data-zoom-src]").forEach((button) => {
    button.addEventListener("click", () => {
      if (!(dialog instanceof HTMLDialogElement)) return;
      dialogImage.src = button.dataset.zoomSrc || "";
      dialogImage.alt = button.querySelector("img")?.alt || "";
      dialogCaption.textContent = button.dataset.zoomCaption || "";
      dialog.showModal();
    });
  });

  dialog?.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });

  const copyButton = document.querySelector("[data-copy-target]");
  copyButton?.addEventListener("click", async () => {
    const target = document.querySelector(`#${copyButton.dataset.copyTarget}`);
    if (!target) return;
    const text = target.textContent;
    const originalLabel = copyButton.textContent;

    try {
      await navigator.clipboard.writeText(text);
      copyButton.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const selection = window.getSelection();
      selection?.removeAllRanges();
      selection?.addRange(range);
      copyButton.textContent = "Selected";
    }

    window.setTimeout(() => {
      copyButton.textContent = originalLabel;
    }, 1600);
  });
})();
