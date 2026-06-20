import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import CaptionStyleControls from "@/components/caption-style-controls";

class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

globalThis.ResizeObserver = ResizeObserverMock;

describe("CaptionStyleControls", () => {
  it("keeps the core caption controls together and updates colors", () => {
    const onFontColorChange = vi.fn();
    const onHighlightColorChange = vi.fn();

    render(
      <CaptionStyleControls
        disabled={false}
        availableTemplates={[
          {
            id: "tiktok",
            name: "TikTok",
            description: "Karaoke",
            animation: "karaoke",
          },
        ]}
        captionTemplate="tiktok"
        onTemplateChange={vi.fn()}
        captionAlignment="center"
        onCaptionAlignmentChange={vi.fn()}
        captionPosition={{ x: 0.5, y: 0.75, rotation: 0 }}
        setCaptionPosition={vi.fn()}
        captionBackgroundEnabled
        onCaptionBackgroundEnabledChange={vi.fn()}
        captionBackgroundColor="#000000E6"
        onCaptionBackgroundColorChange={vi.fn()}
        availableFonts={[{ name: "Cairo", display_name: "Cairo" }]}
        filteredFonts={[{ name: "Cairo", display_name: "Cairo" }]}
        fontFamily="Cairo"
        onFontFamilyChange={vi.fn()}
        fontSearch=""
        onFontSearchChange={vi.fn()}
        fontLoadError={null}
        canUploadCustomFonts
        isUploadingFont={false}
        onFontUpload={vi.fn()}
        fontSize={24}
        onFontSizeChange={vi.fn()}
        fontColor="#FFFFFF"
        onFontColorChange={onFontColorChange}
        captionHighlightColor="#FE2C55"
        onCaptionHighlightColorChange={onHighlightColorChange}
      />,
    );

    expect(screen.getByText("Caption Studio")).toBeInTheDocument();
    expect(screen.getByText("Size: 24px")).toBeInTheDocument();
    fireEvent.change(screen.getByDisplayValue("#FFFFFF"), {
      target: { value: "#00FF00" },
    });
    fireEvent.change(screen.getByDisplayValue("#FE2C55"), {
      target: { value: "#FF0000" },
    });
    expect(onFontColorChange).toHaveBeenCalledWith("#00FF00");
    expect(onHighlightColorChange).toHaveBeenCalledWith("#FF0000");
  });
});
