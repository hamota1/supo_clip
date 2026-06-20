"use client";

import { useRef, type ChangeEvent, type Dispatch, type SetStateAction } from "react";
import { Move, Paintbrush, Palette, RotateCcw, Sparkles, Type } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import type { CaptionPosition } from "@/components/caption-overlay";

interface FontOption {
  name: string;
  display_name: string;
}

interface CaptionTemplateOption {
  id: string;
  name: string;
  description: string;
  animation: string;
}

interface CaptionStyleControlsProps {
  disabled: boolean;
  availableTemplates: CaptionTemplateOption[];
  captionTemplate: string;
  onTemplateChange: (value: string) => void;
  captionAlignment: string;
  onCaptionAlignmentChange: (value: string) => void;
  captionPosition: CaptionPosition;
  setCaptionPosition: Dispatch<SetStateAction<CaptionPosition>>;
  captionBackgroundEnabled: boolean;
  onCaptionBackgroundEnabledChange: (value: boolean) => void;
  captionBackgroundColor: string;
  onCaptionBackgroundColorChange: (value: string) => void;
  availableFonts: FontOption[];
  filteredFonts: FontOption[];
  fontFamily: string;
  onFontFamilyChange: (value: string) => void;
  fontSearch: string;
  onFontSearchChange: (value: string) => void;
  fontLoadError: string | null;
  canUploadCustomFonts: boolean;
  isUploadingFont: boolean;
  onFontUpload: (event: ChangeEvent<HTMLInputElement>) => void;
  fontSize: number;
  onFontSizeChange: (value: number) => void;
  fontColor: string;
  onFontColorChange: (value: string) => void;
  captionHighlightColor: string;
  onCaptionHighlightColorChange: (value: string) => void;
}

const TEXT_COLORS = ["#FFFFFF", "#000000", "#FFD700", "#FF6B6B", "#4ECDC4", "#45B7D1"];

export default function CaptionStyleControls({
  disabled,
  availableTemplates,
  captionTemplate,
  onTemplateChange,
  captionAlignment,
  onCaptionAlignmentChange,
  captionPosition,
  setCaptionPosition,
  captionBackgroundEnabled,
  onCaptionBackgroundEnabledChange,
  captionBackgroundColor,
  onCaptionBackgroundColorChange,
  availableFonts,
  filteredFonts,
  fontFamily,
  onFontFamilyChange,
  fontSearch,
  onFontSearchChange,
  fontLoadError,
  canUploadCustomFonts,
  isUploadingFont,
  onFontUpload,
  fontSize,
  onFontSizeChange,
  fontColor,
  onFontColorChange,
  captionHighlightColor,
  onCaptionHighlightColorChange,
}: CaptionStyleControlsProps) {
  const fontUploadInputRef = useRef<HTMLInputElement | null>(null);
  const selectedTemplate = availableTemplates.find((template) => template.id === captionTemplate);

  return (
    <Card className="border-stone-200">
      <CardContent className="space-y-5 px-4 pb-4 pt-0">
        <div className="flex items-center gap-2 text-sm font-semibold text-stone-900">
          <Paintbrush className="h-4 w-4 text-cyan-500" />
          Caption Studio
        </div>

        <div className="space-y-2">
          <label className="flex items-center gap-2 text-sm text-stone-600">
            <Sparkles className="h-3.5 w-3.5" />
            Style
          </label>
          <Select value={captionTemplate} onValueChange={onTemplateChange} disabled={disabled}>
            <SelectTrigger className="w-full">
              <SelectValue>
                {selectedTemplate?.name || "Select style"}
              </SelectValue>
            </SelectTrigger>
            <SelectContent>
              {availableTemplates.length > 0 ? (
                availableTemplates.map((template) => (
                  <SelectItem key={template.id} value={template.id} className="py-3">
                    <span className="font-medium">{template.name}</span>
                    <span className="ml-2 text-xs text-gray-500">{template.description}</span>
                  </SelectItem>
                ))
              ) : (
                <SelectItem value="default">Default</SelectItem>
              )}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between gap-3">
            <label className="flex items-center gap-2 text-sm text-stone-600">
              <Type className="h-3.5 w-3.5" />
              Font
            </label>
            <input
              ref={fontUploadInputRef}
              type="file"
              accept=".ttf,.otf"
              onChange={onFontUpload}
              className="hidden"
            />
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={disabled || isUploadingFont || !canUploadCustomFonts}
              onClick={() => fontUploadInputRef.current?.click()}
            >
              {isUploadingFont ? "Uploading..." : "Upload"}
            </Button>
          </div>
          <Input
            type="text"
            value={fontSearch}
            onChange={(event) => onFontSearchChange(event.target.value)}
            placeholder={`Search ${availableFonts.length} fonts`}
            disabled={disabled}
          />
          <Select value={fontFamily} onValueChange={onFontFamilyChange} disabled={disabled}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder="Select font" />
            </SelectTrigger>
            <SelectContent>
              {filteredFonts.map((font) => (
                <SelectItem key={font.name} value={font.name}>
                  <span style={{ fontFamily: `'${font.name}', system-ui, sans-serif` }}>
                    {font.display_name}
                  </span>
                </SelectItem>
              ))}
              {availableFonts.length === 0 && (
                <SelectItem value="TikTokSans-Regular">TikTok Sans Regular</SelectItem>
              )}
              {availableFonts.length > 0 && filteredFonts.length === 0 && (
                <SelectItem value="__no_match__" disabled>
                  No fonts match your search
                </SelectItem>
              )}
            </SelectContent>
          </Select>
          {!canUploadCustomFonts && (
            <p className="text-xs text-amber-700">Custom font upload is available on paid plans.</p>
          )}
          {fontLoadError && <p className="text-xs text-amber-700">{fontLoadError}</p>}
        </div>

        <div className="space-y-2">
          <label className="text-sm text-stone-600">Size: {fontSize}px</label>
          <Slider
            value={[fontSize]}
            onValueChange={([value]) => onFontSizeChange(value)}
            max={48}
            min={12}
            step={2}
            disabled={disabled}
          />
          <div className="flex justify-between text-xs text-stone-400">
            <span>12px</span>
            <span>48px</span>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <ColorControl
            label="Text"
            value={fontColor}
            disabled={disabled}
            onChange={onFontColorChange}
          />
          {selectedTemplate?.animation === "karaoke" && (
            <ColorControl
              label="Highlight"
              value={captionHighlightColor}
              disabled={disabled}
              onChange={onCaptionHighlightColorChange}
            />
          )}
        </div>

        <div className="flex flex-wrap gap-1.5">
          {TEXT_COLORS.map((color) => (
            <button
              key={color}
              type="button"
              onClick={() => onFontColorChange(color)}
              disabled={disabled}
              className="h-6 w-6 rounded border-2 border-stone-300 transition-transform hover:scale-110 disabled:cursor-not-allowed"
              style={{ backgroundColor: color }}
              title={color}
            />
          ))}
        </div>

        <div className="space-y-3 rounded-lg border bg-stone-50 p-3">
          <div className="flex items-center justify-between">
            <label className="text-sm font-medium text-stone-900">Background</label>
            <Switch
              checked={captionBackgroundEnabled}
              onCheckedChange={onCaptionBackgroundEnabledChange}
              disabled={disabled}
            />
          </div>
          {captionBackgroundEnabled && (
            <ColorControl
              label="Box color"
              value={captionBackgroundColor}
              disabled={disabled}
              allowAlpha
              onChange={onCaptionBackgroundColorChange}
            />
          )}
        </div>

        <div className="space-y-2">
          <label className="text-sm text-stone-600">Alignment</label>
          <Select value={captionAlignment} onValueChange={onCaptionAlignmentChange} disabled={disabled}>
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="left">Left</SelectItem>
              <SelectItem value="center">Center</SelectItem>
              <SelectItem value="right">Right</SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-4 rounded-lg border bg-stone-50 p-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Move className="h-4 w-4 text-cyan-500" />
              <h3 className="text-sm font-medium text-stone-900">Position</h3>
            </div>
            <Button
              type="button"
              size="icon"
              variant="ghost"
              title="Reset caption position"
              onClick={() => setCaptionPosition({ x: 0.5, y: 0.75, rotation: 0 })}
              disabled={disabled}
              className="h-8 w-8"
            >
              <RotateCcw className="h-4 w-4" />
            </Button>
          </div>
          <PositionSlider
            label="X"
            value={captionPosition.x * 100}
            minimum={2}
            maximum={98}
            suffix="%"
            disabled={disabled}
            onChange={(value) => setCaptionPosition((current) => ({ ...current, x: value / 100 }))}
          />
          <PositionSlider
            label="Y"
            value={captionPosition.y * 100}
            minimum={2}
            maximum={98}
            suffix="%"
            disabled={disabled}
            onChange={(value) => setCaptionPosition((current) => ({ ...current, y: value / 100 }))}
          />
          <PositionSlider
            label="Tilt"
            value={captionPosition.rotation}
            minimum={-45}
            maximum={45}
            suffix="deg"
            disabled={disabled}
            onChange={(value) => setCaptionPosition((current) => ({ ...current, rotation: value }))}
          />
        </div>
      </CardContent>
    </Card>
  );
}

function ColorControl({
  label,
  value,
  disabled,
  allowAlpha = false,
  onChange,
}: {
  label: string;
  value: string;
  disabled: boolean;
  allowAlpha?: boolean;
  onChange: (value: string) => void;
}) {
  const pickerValue = /^#[0-9A-Fa-f]{6}/.test(value) ? value.slice(0, 7) : "#000000";

  return (
    <div className="min-w-0 space-y-2">
      <label className="flex items-center gap-1.5 text-sm text-stone-600">
        <Palette className="h-3.5 w-3.5" />
        {label}
      </label>
      <div className="flex items-center gap-2">
        <input
          type="color"
          value={pickerValue}
          onChange={(event) => onChange(event.target.value + (allowAlpha ? "E6" : ""))}
          disabled={disabled}
          className="h-8 w-9 flex-none cursor-pointer rounded border border-stone-300 disabled:cursor-not-allowed"
        />
        <Input
          type="text"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          disabled={disabled}
          className="h-8 min-w-0 flex-1 px-2 text-xs"
        />
      </div>
    </div>
  );
}

function PositionSlider({
  label,
  value,
  minimum,
  maximum,
  suffix,
  disabled,
  onChange,
}: {
  label: string;
  value: number;
  minimum: number;
  maximum: number;
  suffix: string;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  return (
    <div className="grid grid-cols-[34px_1fr_48px] items-center gap-2 text-xs text-stone-500">
      <span>{label}</span>
      <Slider
        min={minimum}
        max={maximum}
        step={1}
        value={[value]}
        onValueChange={([nextValue]) => onChange(nextValue)}
        disabled={disabled}
      />
      <span className="text-right tabular-nums">
        {Math.round(value)}{suffix}
      </span>
    </div>
  );
}
