import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import CaptionOverlay, {
  getCaptionActiveWordIndex,
  getCaptionPreviewFontSize,
  normalizeCaptionPosition,
} from "@/components/caption-overlay";

describe("CaptionOverlay", () => {
  it("normalizes free-position values and calculates the live word", () => {
    expect(normalizeCaptionPosition({ x: -1, y: 2, rotation: 90 })).toEqual({
      x: 0.02,
      y: 0.98,
      rotation: 45,
    });
    expect(getCaptionActiveWordIndex("one two three", 0, 3, 1.4)).toBe(1);
    expect(getCaptionPreviewFontSize(24)).toBeCloseTo(14.4);
  });

  it("renders the active word and supports keyboard positioning", () => {
    const onPositionChange = vi.fn();
    render(
      <div className="relative h-96 w-64">
        <CaptionOverlay
          text="hello world"
          activeWordIndex={1}
          position={{ x: 0.5, y: 0.75, rotation: 0 }}
          alignment="center"
          fontFamily="Cairo"
          fontSize={24}
          fontColor="#FFFFFF"
          backgroundEnabled
          backgroundColor="#000000E6"
          template={{ highlight_color: "#FE2C55" }}
          draggable
          onPositionChange={onPositionChange}
        />
      </div>,
    );

    expect(screen.getByText("world")).toHaveStyle({ color: "#FE2C55" });
    expect(screen.getByRole("application")).toHaveStyle({
      transform: "translate(-50%, -100%) rotate(0deg)",
      transformOrigin: "center bottom",
    });
    fireEvent.keyDown(screen.getByRole("application"), { key: "ArrowUp" });
    expect(onPositionChange).toHaveBeenCalledWith({
      x: 0.5,
      y: 0.74,
      rotation: 0,
    });
  });

  it("keeps long captions centered and inside the preview safe width", () => {
    const { container } = render(
      <div className="relative h-96 w-64">
        <CaptionOverlay
          text="هذا كابشن طويل يجب أن يظل في منتصف الفيديو دون الخروج من أحد الجانبين"
          position={{ x: 0.5, y: 0.75, rotation: 0 }}
          alignment="center"
          fontFamily="Cairo"
          fontSize={24}
          fontColor="#FFFFFF"
          backgroundEnabled
          backgroundColor="#000000E6"
        />
      </div>,
    );

    const caption = container.querySelector("p") as HTMLParagraphElement;
    expect(caption).not.toBeNull();
    expect(caption).toHaveClass("max-w-full", "whitespace-normal", "break-words");
    expect(caption.parentElement).toHaveClass("max-w-[88%]", "text-center");
  });
});
