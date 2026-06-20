"use client";

import { useEffect } from "react";

const SELECTOR = [
  "main > section",
  "main > div",
  "[data-slot='card']",
  ".motion-reveal",
].join(",");

export function MotionOrchestrator() {
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }

    const observed = new WeakSet<Element>();
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("reveal-visible");
          observer.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 },
    );

    const register = (root: ParentNode) => {
      const candidates = [
        ...(root instanceof Element && root.matches(SELECTOR) ? [root] : []),
        ...root.querySelectorAll(SELECTOR),
      ];

      candidates.forEach((element) => {
        if (
          observed.has(element) ||
          element.closest(".theme-preserve") ||
          element.hasAttribute("data-no-reveal")
        ) {
          return;
        }

        observed.add(element);
        element.classList.add("reveal-candidate");

        if (element.getBoundingClientRect().top < window.innerHeight * 0.94) {
          element.classList.add("reveal-visible");
          return;
        }

        observer.observe(element);
      });
    };

    register(document);

    const mutationObserver = new MutationObserver((mutations) => {
      mutations.forEach((mutation) => {
        mutation.addedNodes.forEach((node) => {
          if (node instanceof Element) {
            register(node);
          }
        });
      });
    });

    mutationObserver.observe(document.body, { childList: true, subtree: true });

    return () => {
      mutationObserver.disconnect();
      observer.disconnect();
    };
  }, []);

  return null;
}
