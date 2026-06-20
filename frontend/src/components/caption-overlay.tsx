"use client";

import { useRef, type KeyboardEvent, type PointerEvent } from "react";

export interface CaptionPosition {
  x: number;
  y: number;
  rotation: number;
}

export interface CaptionTemplateStyle {
  highlight_color?: string;
  stroke_color?: string | null;
  stroke_width?: number;
  shadow?: boolean;
}

interface CaptionOverlayProps {
  text: string;
  activeWordIndex?: number;
  position: CaptionPosition;
  alignment?: "left" | "center" | "right" | string;
  fontFamily: string;
  fontSize: number;
  fontColor: string;
  backgroundEnabled: boolean;
  backgroundColor: string;
  template?: CaptionTemplateStyle;
  draggable?: boolean;
  onPositionChange?: (position: CaptionPosition) => void;
  className?: string;
}

const clamp = (value: number, minimum: number, maximum: number) =>
  Math.max(minimum, Math.min(maximum, value));

export const normalizeCaptionPosition = (
  position: Partial<CaptionPosition> | null | undefined,
): CaptionPosition => ({
  x: clamp(Number(position?.x ?? 0.5), 0.02, 0.98),
  y: clamp(Number(position?.y ?? 0.75), 0.02, 0.98),
  rotation: clamp(Number(position?.rotation ?? 0), -45, 45),
});

export const getCaptionActiveWordIndex = (
  text: string,
  start: number,
  end: number,
  currentTime: number,
) => {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (!words.length || currentTime < start || currentTime >= end) return -1;
  const weights = words.map((word) => Math.max(1, Array.from(word).length));
  const totalWeight = weights.reduce((total, weight) => total + weight, 0);
  const progress = clamp((currentTime - start) / Math.max(0.01, end - start), 0, 0.999999);
  let cursor = 0;
  for (let index = 0; index < weights.length; index += 1) {
    cursor += weights[index] / totalWeight;
    if (progress < cursor) return index;
  }
  return words.length - 1;
};

export const getCaptionPreviewFontSize = (fontSize: number) =>
  Math.max(8, Number(fontSize || 24) * 0.6);

export default function CaptionOverlay({
  text,
  activeWordIndex = -1,
  position,
  alignment = "center",
  fontFamily,
  fontSize,
  fontColor,
  backgroundEnabled,
  backgroundColor,
  template,
  draggable = false,
  onPositionChange,
  className = "",
}: CaptionOverlayProps) {
  const dragging = useRef(false);
  const dragOffset = useRef({ x: 0, y: 0 });
  const normalizedPosition = normalizeCaptionPosition(position);
  const words = text.trim().split(/\s+/).filter(Boolean);
  const isArabic = /[\u0600-\u06ff]/.test(text);
  const highlightColor = template?.highlight_color || "#FFD700";
  const strokeWidth = Math.max(0, Number(template?.stroke_width || 0));
  const strokeColor = template?.stroke_color || "#000000";

  const updateFromPointer = (event: PointerEvent<HTMLDivElement>) => {
    if (!onPositionChange) return;
    const bounds = event.currentTarget.parentElement?.getBoundingClientRect();
    if (!bounds?.width || !bounds.height) return;
    onPositionChange(
      normalizeCaptionPosition({
        ...normalizedPosition,
        x: (event.clientX - bounds.left) / bounds.width - dragOffset.current.x,
        y: (event.clientY - bounds.top) / bounds.height - dragOffset.current.y,
      }),
    );
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!draggable || !onPositionChange) return;
    const step = event.shiftKey ? 0.025 : 0.01;
    const delta = {
      ArrowLeft: { x: -step, y: 0 },
      ArrowRight: { x: step, y: 0 },
      ArrowUp: { x: 0, y: -step },
      ArrowDown: { x: 0, y: step },
    }[event.key];
    if (!delta) return;
    event.preventDefault();
    onPositionChange(
      normalizeCaptionPosition({
        ...normalizedPosition,
        x: normalizedPosition.x + delta.x,
        y: normalizedPosition.y + delta.y,
      }),
    );
  };

  if (!words.length) return null;

  return (
    <div className={`pointer-events-none absolute inset-0 z-20 ${className}`}>
      <div
        role={draggable ? "application" : undefined}
        tabIndex={draggable ? 0 : undefined}
        aria-label={draggable ? "Caption position" : undefined}
        onKeyDown={handleKeyDown}
        onPointerDown={(event) => {
          if (!draggable) return;
          const bounds = event.currentTarget.parentElement?.getBoundingClientRect();
          if (bounds?.width && bounds.height) {
            dragOffset.current = {
              x: (event.clientX - bounds.left) / bounds.width - normalizedPosition.x,
              y: (event.clientY - bounds.top) / bounds.height - normalizedPosition.y,
            };
          }
          dragging.current = true;
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (dragging.current) updateFromPointer(event);
        }}
        onPointerUp={(event) => {
          dragging.current = false;
          if (event.currentTarget.hasPointerCapture(event.pointerId)) {
            event.currentTarget.releasePointerCapture(event.pointerId);
          }
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
        className={`absolute w-max max-w-[88%] select-none text-center ${
          draggable
            ? "pointer-events-auto cursor-grab rounded-md outline-none transition-shadow hover:ring-1 hover:ring-cyan-300/80 focus-visible:ring-2 focus-visible:ring-cyan-300 active:cursor-grabbing"
            : ""
        }`}
        style={{
          left: `${normalizedPosition.x * 100}%`,
          top: `${normalizedPosition.y * 100}%`,
          transform: `translate(-50%, -100%) rotate(${normalizedPosition.rotation}deg)`,
          transformOrigin: "center bottom",
          touchAction: "none",
        }}
      >
        <p
          dir={isArabic ? "rtl" : "ltr"}
          className="inline-block max-w-full whitespace-normal break-words font-bold"
          style={{
            color: fontColor,
            fontFamily: `'${fontFamily}', system-ui, sans-serif`,
            fontSize: `${fontSize}px`,
            lineHeight: 1.25,
            textAlign: alignment === "left" ? "left" : alignment === "right" ? "right" : "center",
            backgroundColor: backgroundEnabled ? backgroundColor : "transparent",
            padding: backgroundEnabled
              ? `${Math.max(3, fontSize * 0.22)}px ${Math.max(3, fontSize * 0.22)}px`
              : 0,
            borderRadius: backgroundEnabled ? `${Math.max(5, fontSize * 0.32)}px` : 0,
            WebkitTextStroke: strokeWidth
              ? `${Math.max(0.25, strokeWidth * 0.25)}px ${strokeColor}`
              : undefined,
            paintOrder: "stroke fill",
            textShadow: template?.shadow
              ? "0 1px 1px rgba(0,0,0,0.85), 0 0 1px rgba(0,0,0,0.9)"
              : undefined,
          }}
        >
          {words.map((word, index) => (
            <span key={`${word}-${index}`} style={{ color: index === activeWordIndex ? highlightColor : fontColor }}>
              {word}
              {index < words.length - 1 ? " " : ""}
            </span>
          ))}
        </p>
      </div>
    </div>
  );
}
