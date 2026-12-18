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
  const heroHand = document.querySelector(".hero-hand");
  const handVideo = heroHand?.querySelector("video");

  if (heroHand) {
    const supportsVp9 =
      handVideo instanceof HTMLVideoElement &&
      handVideo.canPlayType('video/webm; codecs="vp9"') !== "";
    if (reducedMotion || !supportsVp9) {
      heroHand.remove();
    } else {
      handVideo.play().catch(() => {});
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

  const gainCards = [...document.querySelectorAll("[data-gain-card]")];

  const resetGainCard = (card) => {
    card.querySelectorAll("[data-gain-number]").forEach((number) => {
      number.textContent = Number(number.dataset.from).toFixed(Number(number.dataset.decimals || 0));
    });
    card.querySelectorAll("[data-gain-bar]").forEach((bar) => {
      bar.style.width = `${Number(bar.dataset.from)}%`;
    });
  };

  const animateGainCard = (card) => {
    const numbers = [...card.querySelectorAll("[data-gain-number]")];
    const bars = [...card.querySelectorAll("[data-gain-bar]")];
    bars.forEach((bar) => {
      bar.style.width = `${Number(bar.dataset.to)}%`;
    });

    const duration = 1100;
    let startTime = 0;
    const tick = (now) => {
      if (!startTime) startTime = now;
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      numbers.forEach((number) => {
        const from = Number(number.dataset.from);
        const to = Number(number.dataset.to);
        const decimals = Number(number.dataset.decimals || 0);
        number.textContent = (from + (to - from) * eased).toFixed(decimals);
      });
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };

  if (gainCards.length && !reducedMotion) {
    gainCards.forEach(resetGainCard);
    if ("IntersectionObserver" in window) {
      const gainObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            animateGainCard(entry.target);
            gainObserver.unobserve(entry.target);
          });
        },
        { threshold: 0.35 }
      );
      gainCards.forEach((card) => gainObserver.observe(card));
    } else {
      gainCards.forEach(animateGainCard);
    }
  }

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
