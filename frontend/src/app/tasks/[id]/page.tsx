"use client";

import { useState, useEffect, useCallback, useRef, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useParams, useRouter } from "next/navigation";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Switch } from "@/components/ui/switch";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import CaptionOverlay, {
  getCaptionActiveWordIndex,
  getCaptionPreviewFontSize,
  type CaptionPosition,
} from "@/components/caption-overlay";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
  SheetFooter,
} from "@/components/ui/sheet";
import { useSession } from "@/lib/auth-client";
import { formatSupportMessage, parseApiError } from "@/lib/api-error";
import {
  ArrowLeft,
  ArrowDown,
  ArrowUp,
  Download,
  Star,
  AlertCircle,
  Trash2,
  Edit2,
  X,
  Check,
  Zap,
  MessageSquare,
  TrendingUp,
  Share2,
  Clock,
  Scissors,
  GitMerge,
  RefreshCw,
  Settings2,
  Type,
  Clapperboard,
  FileText,
  Play,
  RotateCcw,
  Split,
  Move,
} from "lucide-react";
import { Tooltip, TooltipTrigger, TooltipContent, TooltipProvider } from "@/components/ui/tooltip";
import { Progress } from "@/components/ui/progress";
import Link from "next/link";
import DynamicVideoPlayer from "@/components/dynamic-video-player";

interface Clip {
  id: string;
  filename: string;
  file_path: string;
  start_time: string;
  end_time: string;
  duration: number;
  text: string;
  relevance_score: number;
  reasoning: string;
  clip_order: number;
  created_at: string;
  video_url: string;
  // Virality scores
  virality_score: number;
  hook_score: number;
  engagement_score: number;
  value_score: number;
  shareability_score: number;
  hook_type: string | null;
}

interface TaskDetails {
  id: string;
  user_id: string;
  source_id: string;
  source_title: string;
  source_type: string;
  status: string;
  progress?: number;
  progress_message?: string;
  clips_count: number;
  created_at: string;
  updated_at: string;
  font_family: string;
  font_size: number;
  font_color: string;
  caption_template: string;
  caption_highlight_color?: string | null;
  caption_alignment?: string;
  caption_background_enabled?: boolean;
  caption_background_color?: string;
  caption_position_x?: number | null;
  caption_position_y?: number | null;
  caption_rotation?: number;
  include_broll: boolean;
  cut_long_pauses?: boolean;
  pause_threshold_ms?: number;
  remove_filler_words?: boolean;
  filtered_words?: string[];
}

interface FontOption {
  name: string;
  display_name: string;
}

interface CaptionReviewSegment {
  index: number;
  start: number;
  end: number;
  text: string;
  originalText: string;
  word_count: number;
  words?: Array<{ text: string; start: number; end: number }>;
}

interface CaptionReviewClip {
  index: number;
  start_time: string;
  end_time: string;
  duration: number;
  text: string;
  originalText: string;
  word_count: number;
  preview_url?: string | null;
  segments: CaptionReviewSegment[];
}

const formatReviewTime = (seconds: number) => {
  const safeSeconds = Math.max(0, seconds || 0);
  const minutes = Math.floor(safeSeconds / 60);
  const remainder = safeSeconds - minutes * 60;
  return `${minutes}:${remainder.toFixed(2).padStart(5, "0")}`;
};

const normalizeReviewFontSize = (value: string | number) => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.max(12, Math.min(72, Math.round(parsed))) : 24;
};


export default function TaskPage() {
  const params = useParams();
  const router = useRouter();
  const { data: session } = useSession();
  const [task, setTask] = useState<TaskDetails | null>(null);
  const [clips, setClips] = useState<Clip[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isEditing, setIsEditing] = useState(false);
  const [editedTitle, setEditedTitle] = useState("");
  const [deletingClipId, setDeletingClipId] = useState<string | null>(null);
  const [exportPreset, setExportPreset] = useState("tiktok");
  const [editorVersion, setEditorVersion] = useState(0);
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [progressMessage, setProgressMessage] = useState("");
  const [selectedClipIds, setSelectedClipIds] = useState<string[]>([]);
  const [captionReviewClips, setCaptionReviewClips] = useState<CaptionReviewClip[]>([]);
  const [isLoadingCaptionReview, setIsLoadingCaptionReview] = useState(false);
  const [isConfirmingCaptionReview, setIsConfirmingCaptionReview] = useState(false);
  const [selectedReviewClipIndex, setSelectedReviewClipIndex] = useState(0);
  const [activeCaptionSegmentIndex, setActiveCaptionSegmentIndex] = useState(0);
  const [captionReviewCurrentTime, setCaptionReviewCurrentTime] = useState(0);
  const captionReviewVideoRef = useRef<HTMLVideoElement | null>(null);
  const captionSegmentRefs = useRef(new Map<number, HTMLDivElement>());


  const [projectFontFamily, setProjectFontFamily] = useState("TikTokSans-Regular");
  const [projectFontSize, setProjectFontSize] = useState("24");
  const [projectFontColor, setProjectFontColor] = useState("#FFFFFF");
  const [projectCaptionTemplate, setProjectCaptionTemplate] = useState("default");
  const [projectCaptionHighlightColor, setProjectCaptionHighlightColor] = useState("");
  const [projectCaptionAlignment, setProjectCaptionAlignment] = useState("center");
  const [projectCaptionBackgroundEnabled, setProjectCaptionBackgroundEnabled] = useState(true);
  const [projectCaptionBackgroundColor, setProjectCaptionBackgroundColor] = useState("#000000E6");
  const [projectCaptionPosition, setProjectCaptionPosition] = useState<CaptionPosition>({ x: 0.5, y: 0.75, rotation: 0 });
  const [projectIncludeBroll, setProjectIncludeBroll] = useState(false);
  const [projectCutLongPauses, setProjectCutLongPauses] = useState(false);
  const [projectPauseThresholdMs, setProjectPauseThresholdMs] = useState("900");
  const [projectRemoveFillerWords, setProjectRemoveFillerWords] = useState(false);
  const [projectFilteredWords, setProjectFilteredWords] = useState("");
  const [isApplyingSettings, setIsApplyingSettings] = useState(false);
  const [settingsSheetOpen, setSettingsSheetOpen] = useState(false);
  const [availableFonts, setAvailableFonts] = useState<FontOption[]>([]);
  const [availableTemplates, setAvailableTemplates] = useState<
    Array<{ id: string; name: string; description: string; animation: string; highlight_color?: string; background?: boolean; background_color?: string; stroke_color?: string | null; stroke_width?: number; shadow?: boolean; position_y?: number }>
  >([]);
  const hasTriggeredAutoRefresh = useRef(false);

  const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
  const taskApiUrl = "/api/tasks";
  const getClipUrl = (videoUrl: string) =>
    videoUrl.startsWith("/api/") ? videoUrl : `/api${videoUrl}`;

  const buildSupportError = useCallback(async (response: Response, fallbackMessage: string) => {
    const parsed = await parseApiError(response, fallbackMessage);
    return formatSupportMessage(parsed);
  }, []);

  const triggerAutoRefresh = useCallback(() => {
    if (hasTriggeredAutoRefresh.current) return;
    hasTriggeredAutoRefresh.current = true;
    setTimeout(() => {
      window.location.reload();
    }, 700);
  }, []);

  const fetchTaskStatus = useCallback(
    async (retryCount = 0, maxRetries = 5) => {
      if (!params.id) return false;

      try {
        const taskResponse = await fetch(`${taskApiUrl}/${params.id}`, {
          cache: "no-store",
        });

        // Handle 404 with retry logic (task might not be persisted yet)
        if (taskResponse.status === 404 && retryCount < maxRetries) {
          console.log(
            `Task not found yet, retrying in ${(retryCount + 1) * 500}ms... (${retryCount + 1}/${maxRetries})`,
          );
          await new Promise((resolve) => setTimeout(resolve, (retryCount + 1) * 500));
          return fetchTaskStatus(retryCount + 1, maxRetries);
        }

        if (!taskResponse.ok) {
          throw new Error(await buildSupportError(taskResponse, `Failed to fetch task: ${taskResponse.status}`));
        }

        const taskData = await taskResponse.json();
        setTask(taskData);
        setProjectFontFamily(taskData.font_family || "TikTokSans-Regular");
        setProjectFontSize(taskData.font_size?.toString() || "24");
        setProjectFontColor(taskData.font_color || "#FFFFFF");
        setProjectCaptionTemplate(taskData.caption_template || "default");
        setProjectCaptionHighlightColor(taskData.caption_highlight_color || "");
        setProjectCaptionAlignment(taskData.caption_alignment || "center");
        setProjectCaptionBackgroundEnabled(taskData.caption_background_enabled ?? true);
        setProjectCaptionBackgroundColor(taskData.caption_background_color || "#000000E6");
        setProjectCaptionPosition({
          x: taskData.caption_position_x ?? 0.5,
          y: taskData.caption_position_y ?? 0.75,
          rotation: taskData.caption_rotation ?? 0,
        });
        setProjectIncludeBroll(!!taskData.include_broll);
        setProjectCutLongPauses(Boolean(taskData.cut_long_pauses));
        setProjectPauseThresholdMs(String(taskData.pause_threshold_ms || 900));
        setProjectRemoveFillerWords(Boolean(taskData.remove_filler_words));
        setProjectFilteredWords((taskData.filtered_words || []).join(", "));

        if (taskData.status === "awaiting_review") {
          setIsLoadingCaptionReview(true);
          try {
            const reviewResponse = await fetch(`${taskApiUrl}/${params.id}/caption-review`, {
              cache: "no-store",
            });
            if (!reviewResponse.ok) {
              throw new Error(await buildSupportError(reviewResponse, "Failed to load caption review"));
            }
            const reviewData = await reviewResponse.json();
            setProjectCaptionPosition({
              x: reviewData.caption_position_x ?? taskData.caption_position_x ?? 0.5,
              y: reviewData.caption_position_y ?? taskData.caption_position_y ?? 0.75,
              rotation: reviewData.caption_rotation ?? taskData.caption_rotation ?? 0,
            });
            setCaptionReviewClips(
              (reviewData.clips || []).map((clip: Omit<CaptionReviewClip, "originalText">) => ({
                ...clip,
                originalText: clip.text,
                segments: (clip.segments || []).map(
                  (segment: Omit<CaptionReviewSegment, "originalText">) => ({
                    ...segment,
                    originalText: segment.text,
                  }),
                ),
              })),
            );
            setSelectedReviewClipIndex(0);
            setActiveCaptionSegmentIndex(0);
          } finally {
            setIsLoadingCaptionReview(false);
          }
        }

        // Fetch clips if task is completed or processing (incremental clips)
        if (taskData.status === "completed" || taskData.status === "processing") {
          const clipsResponse = await fetch(`${taskApiUrl}/${params.id}/clips`, {
            cache: "no-store",
          });

          if (!clipsResponse.ok) {
            throw new Error(await buildSupportError(clipsResponse, `Failed to fetch clips: ${clipsResponse.status}`));
          }

          const clipsData = await clipsResponse.json();
          const nextClips = clipsData.clips || [];
          setClips((prev) => {
            if (taskData.status === "completed") {
              return nextClips;
            }

            const merged = new Map<string, Clip>();
            for (const clip of prev) {
              merged.set(clip.id, clip);
            }
            for (const clip of nextClips) {
              merged.set(clip.id, clip);
            }
            return Array.from(merged.values()).sort(
              (a, b) => (a.clip_order ?? 0) - (b.clip_order ?? 0),
            );
          });
        }

        return true;
      } catch (err) {
        console.error("Error fetching task data:", err);
        setError(err instanceof Error ? err.message : "Failed to load task");
        return false;
      }
    },
    [buildSupportError, params.id, taskApiUrl],
  );

  // Initial fetch - runs immediately, doesn't wait for session
  useEffect(() => {
    if (!params.id) return;

    const fetchTaskData = async () => {
      try {
        setIsLoading(true);
        await fetchTaskStatus();
      } finally {
        setIsLoading(false);
      }
    };

    fetchTaskData();
  }, [params.id, fetchTaskStatus]);

  useEffect(() => {
    const loadFonts = async () => {
      try {
        const response = await fetch("/api/fonts", { cache: "no-store" });
        if (!response.ok) {
          return;
        }
        const data = await response.json();
        const fonts: Array<FontOption & { format?: string }> = data.fonts || [];
        setAvailableFonts(fonts);
        const styleElement = document.createElement("style");
        styleElement.id = "task-custom-fonts";
        styleElement.innerHTML = fonts
          .map(
            (font) => `@font-face{font-family:'${font.name}';src:url('/api/fonts/${font.name}') format('${font.format === "otf" ? "opentype" : "truetype"}');font-weight:normal;font-style:normal;}`,
          )
          .join("\n");
        document.getElementById("task-custom-fonts")?.remove();
        document.head.appendChild(styleElement);
      } catch (loadError) {
        console.error("Failed to load fonts:", loadError);
      }
    };

    void loadFonts();

    const loadTemplates = async () => {
      try {
        const response = await fetch(`${apiUrl}/caption-templates`);
        if (response.ok) {
          const data = await response.json();
          setAvailableTemplates(data.templates || []);
        }
      } catch (error) {
        console.error("Failed to load caption templates:", error);
      }
    };
    void loadTemplates();
  }, [apiUrl]);

  // SSE effect - real-time progress updates
  useEffect(() => {
    const taskStatus = task?.status;
    if (!params.id || !taskStatus) return;

    // Only connect to SSE if task is queued or processing
    if (taskStatus !== "queued" && taskStatus !== "processing") return;

    const eventSource = new EventSource(`${taskApiUrl}/${params.id}/progress`);

    console.log("📡 Connected to SSE for real-time progress");

    eventSource.addEventListener("status", (e) => {
      const data = JSON.parse(e.data);
      console.log("📊 Status:", data);
      setProgress(data.progress || 0);
      setProgressMessage(data.message || "");

      if (data.status === "completed") {
        void fetchTaskStatus().then(() => triggerAutoRefresh());
      } else if (data.status === "awaiting_review") {
        void fetchTaskStatus();
      }
    });

    eventSource.addEventListener("progress", (e) => {
      const data = JSON.parse(e.data);
      console.log("📈 Progress:", data);
      setProgress(data.progress || 0);
      setProgressMessage(data.message || "");

      // Update task status if provided
      if (data.status) {
        setTask((currentTask) => (currentTask ? { ...currentTask, status: data.status } : currentTask));

        if (data.status === "completed") {
          void fetchTaskStatus().then(() => triggerAutoRefresh());
        } else if (data.status === "awaiting_review") {
          void fetchTaskStatus();
        }
      }
    });

    eventSource.addEventListener("clip_ready", (e) => {
      const data = JSON.parse(e.data);
      console.log("🎬 Clip ready:", data.clip_index + 1, "/", data.total_clips);
      if (data.clip) {
        setClips((prev) => {
          const exists = prev.some((c: Clip) => c.id === data.clip.id);
          if (exists) return prev;
          return [...prev, data.clip].sort(
            (a: Clip, b: Clip) => (a.clip_order ?? 0) - (b.clip_order ?? 0),
          );
        });
      }
    });

    eventSource.addEventListener("close", async (e) => {
      const data = JSON.parse(e.data);
      console.log("✅ Task completed:", data.status);
      eventSource.close();

      // Refresh task and clips
      await fetchTaskStatus();
      if (data.status === "completed") {
        triggerAutoRefresh();
      }
    });

    eventSource.addEventListener("error", (e) => {
      console.error("❌ SSE error:", e);
      const maybeMessageEvent = e as MessageEvent<string>;
      if (typeof maybeMessageEvent.data === "string" && maybeMessageEvent.data.length > 0) {
        const data = JSON.parse(maybeMessageEvent.data);
        setError(data.error || "Connection error");
      }
      eventSource.close();
    });

    return () => {
      console.log("🔌 Disconnecting SSE");
      eventSource.close();
    };
  }, [params.id, task?.status, fetchTaskStatus, taskApiUrl, triggerAutoRefresh]); // Re-run when task status changes

  const formatDuration = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  };

  const getScoreColor = (score: number) => {
    if (score >= 0.8) return "bg-green-100 text-green-800";
    if (score >= 0.6) return "bg-yellow-100 text-yellow-800";
    return "bg-red-100 text-red-800";
  };

  const getViralityColor = (score: number) => {
    if (score >= 80) return "text-green-600";
    if (score >= 60) return "text-yellow-600";
    if (score >= 40) return "text-orange-600";
    return "text-red-600";
  };

  const getViralityBgColor = (score: number) => {
    if (score >= 80) return "bg-green-500";
    if (score >= 60) return "bg-yellow-500";
    if (score >= 40) return "bg-orange-500";
    return "bg-red-500";
  };

  const getHookTypeLabel = (hookType: string | null) => {
    const labels: Record<string, string> = {
      question: "Question Hook",
      statement: "Bold Statement",
      statistic: "Data/Stats",
      story: "Story Hook",
      contrast: "Contrast Hook",
      none: "No Hook",
    };
    return labels[hookType || "none"] || hookType || "None";
  };

  const handleEditTitle = async () => {
    if (!editedTitle.trim() || !session?.user?.id || !params.id) return;

    try {
      const response = await fetch(`${taskApiUrl}/${params.id}`, {
        method: "PATCH",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ title: editedTitle }),
      });

      if (response.ok) {
        setTask(task ? { ...task, source_title: editedTitle } : null);
        setIsEditing(false);
      } else {
        alert(await buildSupportError(response, "Failed to update title"));
      }
    } catch (err) {
      console.error("Error updating title:", err);
      alert(err instanceof Error ? err.message : "Failed to update title");
    }
  };

  const handleDeleteTask = async () => {
    if (!session?.user?.id || !params.id) return;

    setIsDeleting(true);
    try {
      const response = await fetch(`${taskApiUrl}/${params.id}`, {
        method: "DELETE",
      });

      if (response.ok) {
        router.push("/list");
      } else {
        alert(await buildSupportError(response, "Failed to delete task"));
      }
    } catch (err) {
      console.error("Error deleting task:", err);
      alert(err instanceof Error ? err.message : "Failed to delete task");
    } finally {
      setIsDeleting(false);
      setShowDeleteDialog(false);
    }
  };

  const handleDeleteClip = async (clipId: string) => {
    if (!session?.user?.id || !params.id) return;

    try {
      const response = await fetch(`${taskApiUrl}/${params.id}/clips/${clipId}`, {
        method: "DELETE",
      });

      if (response.ok) {
        setClips(clips.filter((clip) => clip.id !== clipId));
        setDeletingClipId(null);
      } else {
        alert(await buildSupportError(response, "Failed to delete clip"));
      }
    } catch (err) {
      console.error("Error deleting clip:", err);
      alert(err instanceof Error ? err.message : "Failed to delete clip");
    }
  };

  const handleToggleClipSelection = (clipId: string) => {
    setSelectedClipIds((prev) => {
      if (prev.includes(clipId)) {
        return prev.filter((id) => id !== clipId);
      }
      return [...prev, clipId];
    });
  };



  const handleMergeClips = async () => {
    if (!session?.user?.id || !params.id || selectedClipIds.length < 2) return;
    const response = await fetch(`${taskApiUrl}/${params.id}/clips/merge`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ clip_ids: selectedClipIds }),
    });
    if (!response.ok) {
      alert(await buildSupportError(response, "Failed to merge clips"));
      return;
    }
    setSelectedClipIds([]);
    await fetchTaskStatus();
    setEditorVersion((v) => v + 1);
  };



  const handleApplyProjectSettings = async () => {
    if (!session?.user?.id || !params.id) return;
    const parsedSize = Number(projectFontSize || "24");
    const safeFontSize = Number.isFinite(parsedSize) ? Math.max(12, Math.min(72, Math.round(parsedSize))) : 24;
    const normalizedColor = /^#[0-9A-Fa-f]{6}$/.test(projectFontColor) ? projectFontColor : "#FFFFFF";
    const selectedTemplate = availableTemplates.find((template) => template.id === projectCaptionTemplate);
    const normalizedHighlightColor = /^#[0-9A-Fa-f]{6}$/.test(projectCaptionHighlightColor)
      ? projectCaptionHighlightColor
      : selectedTemplate?.highlight_color || "#FFD700";
    const parsedPauseThreshold = Number(projectPauseThresholdMs || "900");
    const safePauseThreshold = Number.isFinite(parsedPauseThreshold)
      ? Math.max(250, Math.min(3000, Math.round(parsedPauseThreshold)))
      : 900;
    const normalizedFilteredWords = projectFilteredWords
      .split(",")
      .map((word) => word.trim().toLowerCase())
      .filter(Boolean);

    setIsApplyingSettings(true);
    setSettingsSheetOpen(false);
    try {
      const response = await fetch(`${taskApiUrl}/${params.id}/settings`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          font_family: projectFontFamily,
          font_size: safeFontSize,
          font_color: normalizedColor,
          caption_template: projectCaptionTemplate,
          caption_highlight_color: normalizedHighlightColor,
          caption_alignment: projectCaptionAlignment,
          caption_background_enabled: projectCaptionBackgroundEnabled,
          caption_background_color: projectCaptionBackgroundColor,
          caption_position_x: projectCaptionPosition.x,
          caption_position_y: projectCaptionPosition.y,
          caption_rotation: projectCaptionPosition.rotation,
          include_broll: projectIncludeBroll,
          cut_long_pauses: projectCutLongPauses,
          pause_threshold_ms: safePauseThreshold,
          remove_filler_words: projectRemoveFillerWords,
          filtered_words: normalizedFilteredWords,
          apply_to_existing: true,
        }),
      });
      if (!response.ok) {
        alert(await buildSupportError(response, "Failed to apply settings"));
        return;
      }
      await fetchTaskStatus();
      setEditorVersion((v) => v + 1);
    } catch (err) {
      alert(`Error applying settings: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsApplyingSettings(false);
    }
  };

  const handleCaptionReviewSegmentTextChange = (
    clipIndex: number,
    segmentIndex: number,
    text: string,
  ) => {
    setCaptionReviewClips((current) =>
      current.map((clip) =>
        clip.index === clipIndex
          ? {
              ...clip,
              segments: clip.segments.map((segment) =>
                segment.index === segmentIndex ? { ...segment, text, words: undefined } : segment,
              ),
            }
          : clip,
      ),
    );
  };

  const updateCaptionReviewSegments = (
    clipIndex: number,
    update: (segments: CaptionReviewSegment[]) => CaptionReviewSegment[],
  ) => {
    setCaptionReviewClips((current) =>
      current.map((clip) => {
        if (clip.index !== clipIndex) return clip;
        const segments = update(clip.segments).map((segment, index) => ({
          ...segment,
          index,
        }));
        return {
          ...clip,
          segments,
          text: segments.map((segment) => segment.text).join(" "),
          word_count: segments.reduce((total, segment) => total + segment.word_count, 0),
        };
      }),
    );
  };

  const splitCaptionReviewSegment = (
    clipIndex: number,
    segmentIndex: number,
    cursorPosition: number,
  ) => {
    updateCaptionReviewSegments(clipIndex, (segments) => {
      const segment = segments[segmentIndex];
      if (!segment) return segments;
      const before = segment.text.slice(0, cursorPosition).trim();
      const after = segment.text.slice(cursorPosition).trim();
      if (!before || !after) return segments;

      const beforeWords = before.split(/\s+/).length;
      const afterWords = after.split(/\s+/).length;
      const ratio = Math.min(0.85, Math.max(0.15, beforeWords / (beforeWords + afterWords)));
      const splitTime = segment.start + (segment.end - segment.start) * ratio;
      return [
        ...segments.slice(0, segmentIndex),
        {
          ...segment,
          text: before,
          originalText: before,
          end: splitTime,
          word_count: beforeWords,
          words: undefined,
        },
        {
          ...segment,
          text: after,
          originalText: after,
          start: splitTime,
          word_count: afterWords,
          words: undefined,
        },
        ...segments.slice(segmentIndex + 1),
      ];
    });
    setActiveCaptionSegmentIndex(segmentIndex);
  };

  const handleCaptionSegmentKeyDown = (
    clipIndex: number,
    segmentIndex: number,
    event: ReactKeyboardEvent<HTMLTextAreaElement>,
  ) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    const cursorPosition = event.currentTarget.selectionStart;
    const before = event.currentTarget.value.slice(0, cursorPosition).trim();
    const after = event.currentTarget.value.slice(cursorPosition).trim();
    if (!before || !after) return;
    event.preventDefault();
    splitCaptionReviewSegment(clipIndex, segmentIndex, cursorPosition);
  };

  const moveCaptionWord = (
    clipIndex: number,
    segmentIndex: number,
    direction: "previous" | "next",
  ) => {
    updateCaptionReviewSegments(clipIndex, (segments) => {
      const current = segments[segmentIndex];
      const adjacentIndex = direction === "previous" ? segmentIndex - 1 : segmentIndex + 1;
      const adjacent = segments[adjacentIndex];
      const currentWords = current?.text.trim().split(/\s+/).filter(Boolean) || [];
      if (!current || !adjacent || currentWords.length < 2) return segments;

      const adjacentWords = adjacent.text.trim().split(/\s+/).filter(Boolean);
      const movedWord =
        direction === "previous" ? currentWords.shift() : currentWords.pop();
      if (!movedWord) return segments;
      const nextSegments = [...segments];
      nextSegments[segmentIndex] = {
        ...current,
        text: currentWords.join(" "),
        word_count: currentWords.length,
        words: undefined,
      };
      const movedAdjacentWords =
        direction === "previous"
          ? [...adjacentWords, movedWord]
          : [movedWord, ...adjacentWords];
      nextSegments[adjacentIndex] = {
        ...adjacent,
        text: movedAdjacentWords.join(" "),
        word_count: movedAdjacentWords.length,
        words: undefined,
      };
      return nextSegments;
    });
  };

  const seekToCaptionSegment = (segment: CaptionReviewSegment) => {
    const video = captionReviewVideoRef.current;
    if (video) {
      video.currentTime = segment.start;
    }
    setCaptionReviewCurrentTime(segment.start);
    setActiveCaptionSegmentIndex(segment.index);
  };

  const syncActiveCaptionSegment = () => {
    const video = captionReviewVideoRef.current;
    const selectedClip = captionReviewClips.find(
      (clip) => clip.index === selectedReviewClipIndex,
    );
    if (!video || !selectedClip) return;
    const currentTime = video.currentTime;
    setCaptionReviewCurrentTime(currentTime);
    const activeSegment = selectedClip.segments.find(
      (segment) => currentTime >= segment.start && currentTime < segment.end,
    );
    if (activeSegment) {
      setActiveCaptionSegmentIndex(activeSegment.index);
    }
  };

  useEffect(() => {
    captionSegmentRefs.current
      .get(activeCaptionSegmentIndex)
      ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [activeCaptionSegmentIndex, selectedReviewClipIndex]);

  const handleConfirmCaptionReview = async () => {
    if (!params.id || captionReviewClips.length === 0) return;
    if (
      captionReviewClips.some((clip) =>
        clip.segments.some((segment) => !segment.text.trim()),
      )
    ) {
      alert("Caption text cannot be empty.");
      return;
    }

    setIsConfirmingCaptionReview(true);
    try {
      const response = await fetch(`${taskApiUrl}/${params.id}/caption-review/confirm`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          font_size: normalizeReviewFontSize(projectFontSize),
          caption_position_x: projectCaptionPosition.x,
          caption_position_y: projectCaptionPosition.y,
          caption_rotation: projectCaptionPosition.rotation,
          clips: captionReviewClips.map((clip) => ({
            index: clip.index,
            segments: clip.segments.map((segment) => ({
              index: segment.index,
              text: segment.text.trim(),
              start: segment.start,
              end: segment.end,
            })),
          })),
        }),
      });
      if (!response.ok) {
        alert(await buildSupportError(response, "Failed to confirm caption text"));
        return;
      }
      setTask((current) =>
        current
          ? {
              ...current,
              status: "queued",
              progress: 71,
              progress_message: "Reviewed captions queued for rendering",
            }
          : current,
      );
      setProgress(71);
      setProgressMessage("Reviewed captions queued for rendering");
    } catch (err) {
      alert(err instanceof Error ? err.message : "Failed to confirm caption text");
    } finally {
      setIsConfirmingCaptionReview(false);
    }
  };

  const handleExportClip = async (clipId: string, fallbackFilename: string) => {
    if (!session?.user?.id || !task?.id) return;

    const response = await fetch(`${taskApiUrl}/${task.id}/clips/${clipId}/export?preset=${exportPreset}`, {
      cache: "no-store",
    });

    if (!response.ok) {
      alert(await buildSupportError(response, "Failed to export clip"));
      return;
    }

    const blob = await response.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = `${fallbackFilename.replace(/\.mp4$/i, "")}_${exportPreset}.mp4`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(blobUrl);
  };

  const handleDownloadClip = (clip: Clip) => {
    if (exportPreset === "original") {
      const link = document.createElement("a");
      link.href = getClipUrl(clip.video_url);
      link.download = clip.filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      return;
    }
    void handleExportClip(clip.id, clip.filename);
  };

  if (isLoading) {
    return (
      <div className="min-h-screen bg-transparent p-4">
        <div className="max-w-6xl mx-auto">
          <div className="mb-6">
            <Skeleton className="h-8 w-48 mb-2" />
            <Skeleton className="h-4 w-96" />
          </div>
          <div className="grid gap-6">
            {[1, 2, 3].map((i) => (
              <Card key={i}>
                <CardContent className="p-6">
                  <Skeleton className="h-48 w-full mb-4" />
                  <Skeleton className="h-4 w-full mb-2" />
                  <Skeleton className="h-4 w-3/4" />
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen bg-transparent p-4">
        <div className="max-w-6xl mx-auto">
          <Alert>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
          <Link href="/" className="mt-4 inline-block">
            <Button variant="outline">
              <ArrowLeft className="w-4 h-4" />
              Back to Home
            </Button>
          </Link>
        </div>
      </div>
    );
  }

  const selectedCaptionReviewClip =
    captionReviewClips.find((clip) => clip.index === selectedReviewClipIndex) ||
    captionReviewClips[0];
  const liveCaptionSegment = selectedCaptionReviewClip?.segments.find(
    (segment) =>
      captionReviewCurrentTime >= segment.start &&
      captionReviewCurrentTime < segment.end,
  );
  const exactLiveWordIndex = liveCaptionSegment?.words?.findIndex(
    (word) =>
      captionReviewCurrentTime >= word.start &&
      captionReviewCurrentTime < word.end,
  );
  const liveCaptionActiveWord =
    typeof exactLiveWordIndex === "number" && exactLiveWordIndex >= 0
      ? exactLiveWordIndex
      : liveCaptionSegment
        ? getCaptionActiveWordIndex(
            liveCaptionSegment.text,
            liveCaptionSegment.start,
            liveCaptionSegment.end,
            captionReviewCurrentTime,
          )
        : -1;
  const liveCaptionTemplate = availableTemplates.find(
    (template) => template.id === projectCaptionTemplate,
  );

  return (
    <div className="min-h-screen bg-transparent">
      {/* Header */}
      <div className="border-b bg-background/75 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-4 py-6">
          <div className="flex items-center gap-4 mb-4">
            <Link href="/">
              <Button variant="ghost" size="sm">
                <ArrowLeft className="w-4 h-4" />
                Back
              </Button>
            </Link>
          </div>

          {task && (
            <div>
              <div className="flex items-center gap-3 mb-2">
                {isEditing ? (
                  <div className="flex items-center gap-2 flex-1">
                    <Input
                      value={editedTitle}
                      onChange={(e) => setEditedTitle(e.target.value)}
                      className="text-2xl font-bold h-auto py-1"
                      autoFocus
                    />
                    <Button size="sm" onClick={handleEditTitle} disabled={!editedTitle.trim()}>
                      <Check className="w-4 h-4" />
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setIsEditing(false);
                        setEditedTitle(task.source_title);
                      }}
                    >
                      <X className="w-4 h-4" />
                    </Button>
                  </div>
                ) : (
                  <>
                    <h1 className={`text-2xl font-bold text-black ${task.status === "processing" || task.status === "queued" ? "shimmer" : ""}`}>{task.source_title}</h1>
                    <div className="flex items-center gap-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => {
                          setIsEditing(true);
                          setEditedTitle(task.source_title);
                        }}
                      >
                        <Edit2 className="w-4 h-4" />
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="text-red-600 hover:text-red-700 hover:bg-red-50"
                        onClick={() => setShowDeleteDialog(true)}
                      >
                        <Trash2 className="w-4 h-4" />
                      </Button>
                    </div>
                  </>
                )}
              </div>
              <div className="flex items-center gap-4 text-sm text-gray-600">
                <Badge variant="outline" className="capitalize">
                  {task.source_type}
                </Badge>
                <TooltipProvider>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span className="flex items-center gap-1 cursor-default">
                        <Clock className="w-4 h-4" />
                        {new Date(task.created_at).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" })}
                      </span>
                    </TooltipTrigger>
                    <TooltipContent>
                      {new Date(task.created_at).toLocaleString(undefined, {
                        year: "numeric",
                        month: "long",
                        day: "numeric",
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                        timeZoneName: "short",
                      })}
                    </TooltipContent>
                  </Tooltip>
                </TooltipProvider>
                {task.status === "completed" ? (
                  <span>
                    {clips.length} {clips.length === 1 ? "clip" : "clips"} generated
                  </span>
                ) : task.status === "processing" ? (
                  <div className="relative group">
                    <Badge className="bg-blue-100 text-blue-800 cursor-default shimmer">Processing</Badge>
                    <div className="absolute top-full mt-2 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-md border bg-popover px-3 py-1.5 text-sm text-popover-foreground shadow-md opacity-0 scale-95 transition-all group-hover:opacity-100 group-hover:scale-100 pointer-events-none">
                      🔍&nbsp;&nbsp;We&apos;re currently processing your video. Check back in a couple minutes.
                    </div>
                  </div>
                ) : task.status === "queued" ? (
                  <Badge className="bg-yellow-100 text-yellow-800">Queued</Badge>
                ) : task.status === "awaiting_review" ? (
                  <Badge className="bg-amber-100 text-amber-900">Caption Review</Badge>
                ) : (
                  <Badge variant="outline" className="capitalize">
                    {task.status}
                  </Badge>
                )}
                {task.status === "completed" && clips.length > 0 && (
                  <Link href={`/tasks/${task.id}/edit`}>
                    <Button size="sm" variant="outline">
                      <Clapperboard className="w-4 h-4" />
                      Open Editor
                    </Button>
                  </Link>
                )}
                {(task.status === "queued" || task.status === "processing") && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={async () => {
                      await fetch(`${taskApiUrl}/${task.id}/cancel`, {
                        method: "POST",
                      });
                      await fetchTaskStatus();
                    }}
                  >
                    Cancel
                  </Button>
                )}
                {(task.status === "cancelled" || task.status === "error") && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={async () => {
                      await fetch(`${taskApiUrl}/${task.id}/resume`, {
                        method: "POST",
                      });
                      await fetchTaskStatus();
                    }}
                  >
                    Resume
                  </Button>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Main Content */}
      <div className="max-w-6xl mx-auto px-4 py-8">
        {task?.status === "processing" || task?.status === "queued" ? (
          <div className="space-y-8">
            {/* Progress indicator */}
            <div className="flex flex-col items-center py-8">
              {/* Minimal animated dots */}
              <div className="relative group flex items-center gap-1.5 mb-8 cursor-default">
                <span className="w-2 h-2 bg-neutral-800 rounded-full animate-[pulse_1.4s_ease-in-out_infinite]" />
                <span className="w-2 h-2 bg-neutral-800 rounded-full animate-[pulse_1.4s_ease-in-out_0.2s_infinite]" />
                <span className="w-2 h-2 bg-neutral-800 rounded-full animate-[pulse_1.4s_ease-in-out_0.4s_infinite]" />
                <div className="absolute top-full mt-3 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-md border bg-popover px-3 py-1.5 text-sm text-popover-foreground shadow-md opacity-0 scale-95 transition-all group-hover:opacity-100 group-hover:scale-100 pointer-events-none">
                  ☕&nbsp;&nbsp;Grab a coffee, and come back to ready-to-post clips.
                </div>
              </div>

              {/* Status message */}
              <p className="shimmer text-neutral-600/60 text-sm tracking-wide mb-8">
                {progressMessage || (task.status === "queued" ? "Waiting in queue" : "Processing")}
              </p>

              {/* Minimal progress bar */}
              {progress > 0 && (
                <div className="w-48">
                  <div className="h-px bg-neutral-200 w-full relative overflow-hidden">
                    <div
                      className="absolute inset-y-0 left-0 bg-neutral-800 transition-all duration-700 ease-out"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-neutral-400 text-center mt-3 tabular-nums">{progress}%</p>
                </div>
              )}
            </div>

          </div>
        ) : task?.status === "awaiting_review" ? (
          <div className="flex flex-col gap-4 lg:h-[calc(100vh-150px)] lg:min-h-[680px] lg:overflow-hidden">
            <div className="shrink-0 border-b pb-4">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2 text-sm font-medium text-amber-800 mb-2">
                    <FileText className="w-4 h-4" />
                    Final caption review
                  </div>
                  <h2 className="text-xl font-semibold text-black">Review the exact text before rendering</h2>
                  <p className="text-sm text-gray-600 mt-1">
                    Correct spelling or transcription mistakes, then continue to render the clips.
                  </p>
                </div>
                <Button
                  onClick={handleConfirmCaptionReview}
                  disabled={
                    isConfirmingCaptionReview ||
                    isLoadingCaptionReview ||
                    captionReviewClips.length === 0 ||
                    captionReviewClips.some((clip) =>
                      clip.segments.some((segment) => !segment.text.trim()),
                    )
                  }
                >
                  {isConfirmingCaptionReview ? (
                    <RefreshCw className="w-4 h-4 animate-spin" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                  {isConfirmingCaptionReview ? "Starting render..." : "Approve & Render"}
                </Button>
              </div>
            </div>

            {isLoadingCaptionReview ? (
              <div className="grid gap-4">
                {[1, 2].map((item) => (
                  <div key={item} className="border rounded-md p-5">
                    <Skeleton className="h-5 w-36 mb-4" />
                    <Skeleton className="h-28 w-full" />
                  </div>
                ))}
              </div>
            ) : (
              <div className="flex min-h-0 flex-1 flex-col gap-4">
                {captionReviewClips.length > 1 && (
                  <div className="flex shrink-0 gap-2 overflow-x-auto border-b pb-3">
                    {captionReviewClips.map((clip) => (
                      <Button
                        key={clip.index}
                        type="button"
                        size="sm"
                        variant={clip.index === selectedReviewClipIndex ? "default" : "outline"}
                        onClick={() => {
                          setSelectedReviewClipIndex(clip.index);
                          setActiveCaptionSegmentIndex(0);
                          setCaptionReviewCurrentTime(0);
                        }}
                      >
                        Clip {clip.index + 1}
                        <span className="text-xs opacity-70">{clip.duration.toFixed(1)}s</span>
                      </Button>
                    ))}
                  </div>
                )}

                {selectedCaptionReviewClip && (
                  <div className="grid min-h-0 flex-1 gap-5 lg:grid-cols-[minmax(340px,0.95fr)_minmax(420px,1.05fr)] lg:overflow-hidden">
                    <div className="min-h-0 overflow-y-auto pr-1 lg:h-full">
                      <div
                        className="relative mx-auto aspect-[9/16] max-h-[82vh] w-full overflow-hidden rounded-md bg-black lg:max-h-[calc(100vh-210px)] lg:max-w-[calc((100vh-210px)*0.5625)]"
                      >
                        {selectedCaptionReviewClip.preview_url ? (
                          <video
                            key={selectedCaptionReviewClip.index}
                            ref={captionReviewVideoRef}
                            src={getClipUrl(selectedCaptionReviewClip.preview_url)}
                            controls
                            playsInline
                            preload="metadata"
                            onTimeUpdate={syncActiveCaptionSegment}
                            onSeeked={syncActiveCaptionSegment}
                            onLoadedMetadata={syncActiveCaptionSegment}
                            className="absolute inset-0 h-full w-full bg-black object-contain"
                          />
                        ) : (
                          <div className="flex aspect-[9/16] items-center justify-center px-6 text-center text-sm text-white/70">
                            Preview unavailable. Timestamped editing is still active.
                          </div>
                        )}
                        {liveCaptionSegment && (
                          <CaptionOverlay
                            text={liveCaptionSegment.text}
                            activeWordIndex={liveCaptionTemplate?.animation === "karaoke" ? liveCaptionActiveWord : -1}
                            position={projectCaptionPosition}
                            alignment={projectCaptionAlignment}
                            fontFamily={projectFontFamily}
                            fontSize={getCaptionPreviewFontSize(normalizeReviewFontSize(projectFontSize))}
                            fontColor={projectFontColor}
                            backgroundEnabled={projectCaptionBackgroundEnabled}
                            backgroundColor={projectCaptionBackgroundColor}
                            template={
                              liveCaptionTemplate
                                ? {
                                    ...liveCaptionTemplate,
                                    highlight_color:
                                      projectCaptionHighlightColor || liveCaptionTemplate.highlight_color,
                                  }
                                : undefined
                            }
                            draggable
                            onPositionChange={setProjectCaptionPosition}
                          />
                        )}
                      </div>
                      <div className="mt-3 space-y-3 rounded-md border bg-gray-50/70 p-3">
                        <div className="flex items-center justify-between gap-3">
                          <div className="flex items-center gap-2 text-xs font-medium text-gray-600">
                            <Move className="h-3.5 w-3.5 text-cyan-500" />
                            Caption Position
                          </div>
                          <Button
                            type="button"
                            size="icon"
                            variant="ghost"
                            title="Reset caption position"
                            onClick={() =>
                              setProjectCaptionPosition({
                                x: 0.5,
                                y: liveCaptionTemplate?.position_y ?? 0.75,
                                rotation: 0,
                              })
                            }
                            className="h-7 w-7"
                          >
                            <RotateCcw className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                        <div className="grid grid-cols-[32px_1fr_36px] items-center gap-2 text-[11px] text-gray-500">
                          <span>Size</span>
                          <Slider
                            min={12}
                            max={72}
                            step={1}
                            value={[normalizeReviewFontSize(projectFontSize)]}
                            onValueChange={([value]) => setProjectFontSize(String(value))}
                          />
                          <span className="text-right tabular-nums">{normalizeReviewFontSize(projectFontSize)}</span>
                          <span>X</span>
                          <Slider
                            min={2}
                            max={98}
                            step={1}
                            value={[projectCaptionPosition.x * 100]}
                            onValueChange={([value]) => setProjectCaptionPosition((current) => ({ ...current, x: value / 100 }))}
                          />
                          <span className="text-right tabular-nums">{Math.round(projectCaptionPosition.x * 100)}%</span>
                          <span>Y</span>
                          <Slider
                            min={2}
                            max={98}
                            step={1}
                            value={[projectCaptionPosition.y * 100]}
                            onValueChange={([value]) => setProjectCaptionPosition((current) => ({ ...current, y: value / 100 }))}
                          />
                          <span className="text-right tabular-nums">{Math.round(projectCaptionPosition.y * 100)}%</span>
                          <span>Tilt</span>
                          <Slider
                            min={-45}
                            max={45}
                            step={1}
                            value={[projectCaptionPosition.rotation]}
                            onValueChange={([value]) => setProjectCaptionPosition((current) => ({ ...current, rotation: value }))}
                          />
                          <span className="text-right tabular-nums">{Math.round(projectCaptionPosition.rotation)}&deg;</span>
                        </div>
                      </div>
                      <div className="mt-3 flex items-center justify-between text-xs text-gray-500">
                        <span>Clip {selectedCaptionReviewClip.index + 1}</span>
                        <span className="tabular-nums">
                          {selectedCaptionReviewClip.start_time} - {selectedCaptionReviewClip.end_time}
                        </span>
                      </div>
                    </div>

                    <div className="min-h-0 overflow-hidden rounded-md border bg-gray-50/70 p-3">
                      <div className="mb-3 flex items-center justify-between gap-3 border-b pb-3">
                        <div>
                          <h3 className="text-sm font-semibold text-black">Caption Segments</h3>
                          <p className="text-xs text-gray-500">Enter splits at the cursor. Shift+Enter adds a line.</p>
                        </div>
                        <Badge variant="outline" className="bg-white tabular-nums">
                          {selectedCaptionReviewClip.segments.length} blocks
                        </Badge>
                      </div>
                      <div className="h-[calc(100%-55px)] space-y-2 overflow-y-auto pr-1">
                      {selectedCaptionReviewClip.segments.map((segment) => {
                        const editedWordCount = segment.text.trim()
                          ? segment.text.trim().split(/\s+/).length
                          : 0;
                        const changed = segment.text !== segment.originalText;
                        const timingChanged = editedWordCount !== segment.word_count;
                        const active = segment.index === activeCaptionSegmentIndex;
                        return (
                          <div
                            key={segment.index}
                            ref={(node) => {
                              if (node) {
                                captionSegmentRefs.current.set(segment.index, node);
                              } else {
                                captionSegmentRefs.current.delete(segment.index);
                              }
                            }}
                            className={`border bg-white transition-colors ${
                              active
                                ? "border-amber-500 ring-1 ring-amber-500"
                                : "border-gray-200"
                            } mx-auto w-full max-w-2xl rounded-md`}
                          >
                            <div className="flex items-center justify-between gap-2 border-b px-3 py-1.5">
                              <button
                                type="button"
                                onClick={() => seekToCaptionSegment(segment)}
                                className="flex min-w-0 items-center gap-2 text-left"
                              >
                                <Play className={`h-3.5 w-3.5 shrink-0 ${active ? "text-amber-700" : "text-gray-400"}`} />
                                <span className="text-xs font-medium tabular-nums text-gray-600">
                                  {formatReviewTime(segment.start)} - {formatReviewTime(segment.end)}
                                </span>
                              </button>
                              <div className="flex items-center gap-1">
                                {segment.index > 0 && (
                                  <Button
                                    type="button"
                                    size="icon"
                                    variant="ghost"
                                    onClick={() =>
                                      moveCaptionWord(
                                        selectedCaptionReviewClip.index,
                                        segment.index,
                                        "previous",
                                      )
                                    }
                                    title="Move first word to previous block"
                                    className="h-7 w-7"
                                  >
                                    <ArrowUp className="h-3.5 w-3.5" />
                                  </Button>
                                )}
                                {segment.index < selectedCaptionReviewClip.segments.length - 1 && (
                                  <Button
                                    type="button"
                                    size="icon"
                                    variant="ghost"
                                    onClick={() =>
                                      moveCaptionWord(
                                        selectedCaptionReviewClip.index,
                                        segment.index,
                                        "next",
                                      )
                                    }
                                    title="Move last word to next block"
                                    className="h-7 w-7"
                                  >
                                    <ArrowDown className="h-3.5 w-3.5" />
                                  </Button>
                                )}
                                <Split className="h-3.5 w-3.5 text-gray-400" aria-hidden="true" />
                                {timingChanged && (
                                  <Badge variant="outline" className="border-amber-300 bg-amber-50 text-amber-800">
                                    Local timing
                                  </Badge>
                                )}
                                {changed && (
                                  <Button
                                    type="button"
                                    size="sm"
                                    variant="ghost"
                                    onClick={() =>
                                      handleCaptionReviewSegmentTextChange(
                                        selectedCaptionReviewClip.index,
                                        segment.index,
                                        segment.originalText,
                                      )
                                    }
                                    title="Reset segment"
                                  >
                                    <RotateCcw className="h-4 w-4" />
                                  </Button>
                                )}
                              </div>
                            </div>
                            <div className="p-2.5">
                              <Textarea
                                dir="auto"
                                value={segment.text}
                                onFocus={() => seekToCaptionSegment(segment)}
                                onKeyDown={(event) =>
                                  handleCaptionSegmentKeyDown(
                                    selectedCaptionReviewClip.index,
                                    segment.index,
                                    event,
                                  )
                                }
                                onChange={(event) =>
                                  handleCaptionReviewSegmentTextChange(
                                    selectedCaptionReviewClip.index,
                                    segment.index,
                                    event.target.value,
                                  )
                                }
                                className="min-h-16 resize-y bg-white text-base leading-7"
                                spellCheck
                              />
                              <div className="mt-2 flex items-center justify-between text-xs text-gray-500">
                                <span>Changes stay inside this timestamp block.</span>
                                <span className="tabular-nums">{editedWordCount} words</span>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        ) : !task ? (
          <div className="flex flex-col items-center justify-center min-h-[50vh] py-16">
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 bg-neutral-300 rounded-full animate-[pulse_1.4s_ease-in-out_infinite]" />
              <span className="w-2 h-2 bg-neutral-300 rounded-full animate-[pulse_1.4s_ease-in-out_0.2s_infinite]" />
              <span className="w-2 h-2 bg-neutral-300 rounded-full animate-[pulse_1.4s_ease-in-out_0.4s_infinite]" />
            </div>
          </div>
        ) : task?.status === "error" ? (
          <Card>
            <CardContent className="p-8 text-center">
              <div className="text-red-600 mb-4">
                <AlertCircle className="w-12 h-12 mx-auto mb-2" />
                <h2 className="text-xl font-semibold">Processing Failed</h2>
              </div>
              <p className="text-gray-600 mb-4">There was an error processing your video. Please try again.</p>
              <Link href="/">
                <Button>
                  <ArrowLeft className="w-4 h-4" />
                  Back to Home
                </Button>
              </Link>
            </CardContent>
          </Card>
        ) : clips.length === 0 ? (
          <Card>
            <CardContent className="p-8 text-center">
              {task?.status === "completed" ? (
                <>
                  <div className="text-yellow-600 mb-4">
                    <AlertCircle className="w-12 h-12 mx-auto mb-2" />
                    <h2 className="text-xl font-semibold">No Clips Generated</h2>
                  </div>
                  <p className="text-gray-600 mb-4">
                    The task completed but no clips were generated. The video may not have had suitable content for
                    clipping.
                  </p>
                  <Link href="/">
                    <Button>
                      <ArrowLeft className="w-4 h-4" />
                      Try Another Video
                    </Button>
                  </Link>
                </>
              ) : (
                <>
                  <div className="w-16 h-16 bg-blue-100 rounded-full flex items-center justify-center mx-auto mb-4">
                    <Clock className="w-8 h-8 text-blue-500 animate-pulse" />
                  </div>
                  <h2 className="text-xl font-semibold text-black mb-2">Still Generating...</h2>
                  <p className="text-gray-600">
                    Your clips are being generated. This page will refresh automatically when they&apos;re ready.
                  </p>
                </>
              )}
            </CardContent>
          </Card>
        ) : (
          <div className="grid gap-6">
            <div className="flex items-center justify-between">
              <Button variant="outline" size="sm" onClick={() => setSettingsSheetOpen(true)}>
                <Settings2 className="w-4 h-4" />
                Project Settings
              </Button>
              {selectedClipIds.length >= 2 && (
                <Button variant="outline" size="sm" onClick={handleMergeClips}>
                  <GitMerge className="w-4 h-4" />
                  Merge Selected ({selectedClipIds.length})
                </Button>
              )}
            </div>

            {isApplyingSettings && (
              <Alert className="border-blue-200 bg-blue-50">
                <RefreshCw className="w-4 h-4 animate-spin text-blue-600" />
                <AlertDescription className="text-blue-800">
                  Applying settings and regenerating clips... This may take a minute. Please wait.
                </AlertDescription>
              </Alert>
            )}

            <Sheet open={settingsSheetOpen} onOpenChange={setSettingsSheetOpen}>
              <SheetContent side="right" className="sm:max-w-md overflow-y-auto">
                <SheetHeader>
                  <SheetTitle className="flex items-center gap-2">
                    <Settings2 className="w-4 h-4" />
                    Project Settings
                  </SheetTitle>
                  <SheetDescription>
                    Configure font, caption, and B-roll settings for this task&apos;s clips.
                  </SheetDescription>
                </SheetHeader>

                <div className="space-y-5 px-4">
                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-gray-500">Font</label>
                    <Select value={projectFontFamily} onValueChange={setProjectFontFamily}>
                      <SelectTrigger>
                        <SelectValue placeholder="Font family" />
                      </SelectTrigger>
                      <SelectContent>
                        {availableFonts.map((font) => (
                          <SelectItem key={font.name} value={font.name}>
                            <span className="flex items-center gap-2">
                              <Type className="w-3 h-3" />
                              {font.display_name}
                            </span>
                          </SelectItem>
                        ))}
                        {availableFonts.length === 0 && (
                          <SelectItem value="TikTokSans-Regular">TikTok Sans Regular</SelectItem>
                        )}
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-gray-500">Size</label>
                    <Input
                      type="number"
                      min={12}
                      max={72}
                      value={projectFontSize}
                      onChange={(e) => setProjectFontSize(e.target.value)}
                      placeholder="Font size"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-gray-500">Color</label>
                    <div className="flex items-center gap-2">
                      <input
                        type="color"
                        value={projectFontColor}
                        onChange={(e) => setProjectFontColor(e.target.value)}
                        className="h-9 w-9 rounded border border-gray-300 cursor-pointer"
                      />
                      <Input
                        value={projectFontColor}
                        onChange={(e) => setProjectFontColor(e.target.value)}
                        placeholder="#FFFFFF"
                      />
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-gray-500">Caption Template</label>
                    <Select
                      value={projectCaptionTemplate}
                      onValueChange={(value) => {
                        setProjectCaptionTemplate(value);
                        const template = availableTemplates.find((item) => item.id === value);
                        setProjectCaptionHighlightColor(template?.highlight_color || "");
                      }}
                    >
                      <SelectTrigger>
                        <SelectValue>
                          {availableTemplates.find((t) => t.id === projectCaptionTemplate)?.name || "Select style"}
                        </SelectValue>
                      </SelectTrigger>
                      <SelectContent>
                        {availableTemplates.map((template) => (
                          <SelectItem key={template.id} value={template.id}>
                            <div>
                              <div className="font-medium">{template.name}</div>
                              <div className="text-xs text-gray-500">{template.description}</div>
                            </div>
                          </SelectItem>
                        ))}
                        {availableTemplates.length === 0 && <SelectItem value="default">Default</SelectItem>}
                      </SelectContent>
                    </Select>
                  </div>

                  {availableTemplates.find((template) => template.id === projectCaptionTemplate)?.animation === "karaoke" && (
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-gray-500">Karaoke Highlight</label>
                      <div className="flex items-center gap-2">
                        <input
                          type="color"
                          value={
                            projectCaptionHighlightColor ||
                            availableTemplates.find((template) => template.id === projectCaptionTemplate)?.highlight_color ||
                            "#FFD700"
                          }
                          onChange={(e) => setProjectCaptionHighlightColor(e.target.value)}
                          className="h-9 w-9 rounded border border-gray-300 cursor-pointer"
                        />
                        <Input
                          value={projectCaptionHighlightColor}
                          onChange={(e) => setProjectCaptionHighlightColor(e.target.value)}
                          placeholder={
                            availableTemplates.find((template) => template.id === projectCaptionTemplate)?.highlight_color ||
                            "#FFD700"
                          }
                        />
                      </div>
                    </div>
                  )}

                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-gray-500">Caption Position</label>
                    <Select value={projectCaptionAlignment} onValueChange={setProjectCaptionAlignment}>
                      <SelectTrigger>
                        <SelectValue placeholder="Position" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="left">Left Aligned</SelectItem>
                        <SelectItem value="center">Center Aligned</SelectItem>
                        <SelectItem value="right">Right Aligned</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="flex flex-col gap-3 p-3 border rounded-lg bg-stone-50">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <div className="w-4 h-4 rounded-sm bg-stone-800" />
                        <div>
                          <h3 className="text-sm font-medium text-stone-900">Background Box</h3>
                          <p className="text-xs text-stone-500">Show a colored box behind text</p>
                        </div>
                      </div>
                      <Switch
                        checked={projectCaptionBackgroundEnabled}
                        onCheckedChange={setProjectCaptionBackgroundEnabled}
                      />
                    </div>
                    {projectCaptionBackgroundEnabled && (
                      <div className="flex items-center justify-between mt-1 pl-7">
                        <label className="text-xs font-medium text-stone-600">Background Color</label>
                        <div className="flex items-center gap-2">
                          <input
                            type="color"
                            value={projectCaptionBackgroundColor.slice(0, 7) || "#000000"}
                            onChange={(e) => {
                              const hex = e.target.value;
                              setProjectCaptionBackgroundColor(hex + "E6");
                            }}
                            className="w-8 h-8 rounded cursor-pointer border-0 p-0 shadow-sm"
                          />
                          <Input
                            type="text"
                            value={projectCaptionBackgroundColor}
                            onChange={(e) => setProjectCaptionBackgroundColor(e.target.value)}
                            className="w-24 h-8 text-xs font-mono bg-white"
                          />
                        </div>
                      </div>
                    )}
                  </div>

                  <label className="flex items-center gap-2 text-sm text-gray-700">
                    <input
                      type="checkbox"
                      checked={projectIncludeBroll}
                      onChange={(e) => setProjectIncludeBroll(e.target.checked)}
                      className="rounded"
                    />
                    Include B-roll
                  </label>

                  <div className="rounded-lg border bg-gray-50 p-3 space-y-3">
                    <div>
                      <div className="text-sm font-medium text-gray-900">Clip cleanup</div>
                      <div className="text-xs text-gray-500">Apply silence and filler-word cuts to regenerated clips.</div>
                    </div>

                    <label className="flex items-center gap-2 text-sm text-gray-700">
                      <input
                        type="checkbox"
                        checked={projectCutLongPauses}
                        onChange={(e) => setProjectCutLongPauses(e.target.checked)}
                        className="rounded"
                      />
                      Cut long pauses
                    </label>

                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-gray-500">Pause threshold (ms)</label>
                      <Input
                        type="number"
                        min={250}
                        max={3000}
                        step={50}
                        value={projectPauseThresholdMs}
                        onChange={(e) => setProjectPauseThresholdMs(e.target.value)}
                        disabled={!projectCutLongPauses}
                      />
                    </div>

                    <label className="flex items-center gap-2 text-sm text-gray-700">
                      <input
                        type="checkbox"
                        checked={projectRemoveFillerWords}
                        onChange={(e) => setProjectRemoveFillerWords(e.target.checked)}
                        className="rounded"
                      />
                      Remove filler words
                    </label>

                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-gray-500">Extra filtered words or phrases</label>
                      <Input
                        value={projectFilteredWords}
                        onChange={(e) => setProjectFilteredWords(e.target.value)}
                        placeholder="basically, literally, to be honest"
                      />
                    </div>
                  </div>
                </div>

                <SheetFooter>
                  <Button
                    className="w-full"
                    onClick={() => handleApplyProjectSettings()}
                    disabled={isApplyingSettings}
                  >
                    {isApplyingSettings ? "Applying..." : "Apply to All Clips"}
                  </Button>
                </SheetFooter>
              </SheetContent>
            </Sheet>

            {clips.map((clip) => (
              <Card key={clip.id} className="overflow-hidden">
                <CardContent className="p-0">
                  <div className="flex flex-col lg:flex-row">
                    {/* Video Player */}
                    <div className="relative flex-shrink-0 bg-black rounded-lg overflow-hidden m-3">
                      <DynamicVideoPlayer
                        key={`${clip.id}-${editorVersion}`}
                        src={`${getClipUrl(clip.video_url)}?v=${editorVersion}`}
                        poster="/placeholder-video.jpg"
                      />
                    </div>

                    {/* Clip Details */}
                    <div className="p-6 flex-1">
                      <div className="flex items-start justify-between mb-4">
                        <div>
                          <label className="flex items-center gap-2 text-xs text-gray-600 mb-2">
                            <input
                              type="checkbox"
                              checked={selectedClipIds.includes(clip.id)}
                              onChange={() => handleToggleClipSelection(clip.id)}
                            />
                            Select for merge
                          </label>
                          <h3 className="font-semibold text-lg text-black mb-1">Clip {clip.clip_order}</h3>
                          <div className="flex items-center gap-2 text-sm text-gray-600">
                            <span>
                              {clip.start_time} - {clip.end_time}
                            </span>
                            <span>•</span>
                            <span>{formatDuration(clip.duration)}</span>
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          {/* Virality Score Badge */}
                          {clip.virality_score > 0 && (
                            <Badge className={`${getViralityBgColor(clip.virality_score)} text-white`}>
                              <Zap className="w-3 h-3 mr-1" />
                              {clip.virality_score}
                            </Badge>
                          )}
                          <Badge className={getScoreColor(clip.relevance_score)}>
                            <Star className="w-3 h-3 mr-1" />
                            {(clip.relevance_score * 100).toFixed(0)}%
                          </Badge>
                        </div>
                      </div>

                      {/* Virality Score Breakdown */}
                      {clip.virality_score > 0 && (
                        <div className="mb-4 p-3 bg-gray-50 rounded-lg">
                          <div className="flex items-center justify-between mb-3">
                            <h4 className="font-medium text-black text-sm flex items-center gap-2">
                              <Zap className="w-4 h-4" />
                              Virality Score
                            </h4>
                            <span className={`text-lg font-bold ${getViralityColor(clip.virality_score)}`}>
                              {clip.virality_score}/100
                            </span>
                          </div>

                          <div className="grid grid-cols-2 gap-3 text-xs">
                            {/* Hook Score */}
                            <div className="space-y-1">
                              <div className="flex items-center justify-between">
                                <span className="flex items-center gap-1 text-gray-600">
                                  <MessageSquare className="w-3 h-3" />
                                  Hook
                                </span>
                                <span className="font-medium">{clip.hook_score}/25</span>
                              </div>
                              <Progress value={(clip.hook_score / 25) * 100} className="h-1.5" />
                            </div>

                            {/* Engagement Score */}
                            <div className="space-y-1">
                              <div className="flex items-center justify-between">
                                <span className="flex items-center gap-1 text-gray-600">
                                  <TrendingUp className="w-3 h-3" />
                                  Engagement
                                </span>
                                <span className="font-medium">{clip.engagement_score}/25</span>
                              </div>
                              <Progress value={(clip.engagement_score / 25) * 100} className="h-1.5" />
                            </div>

                            {/* Value Score */}
                            <div className="space-y-1">
                              <div className="flex items-center justify-between">
                                <span className="flex items-center gap-1 text-gray-600">
                                  <Star className="w-3 h-3" />
                                  Value
                                </span>
                                <span className="font-medium">{clip.value_score}/25</span>
                              </div>
                              <Progress value={(clip.value_score / 25) * 100} className="h-1.5" />
                            </div>

                            {/* Shareability Score */}
                            <div className="space-y-1">
                              <div className="flex items-center justify-between">
                                <span className="flex items-center gap-1 text-gray-600">
                                  <Share2 className="w-3 h-3" />
                                  Shareability
                                </span>
                                <span className="font-medium">{clip.shareability_score}/25</span>
                              </div>
                              <Progress value={(clip.shareability_score / 25) * 100} className="h-1.5" />
                            </div>
                          </div>

                          {clip.hook_type && clip.hook_type !== "none" && (
                            <div className="mt-3 pt-2 border-t">
                              <Badge variant="outline" className="text-xs">
                                {getHookTypeLabel(clip.hook_type)}
                              </Badge>
                            </div>
                          )}
                        </div>
                      )}

                      {clip.text && (
                        <div className="mb-4">
                          <h4 className="font-medium text-black mb-2">Transcript</h4>
                          <p className="text-sm text-gray-700 bg-gray-50 p-3 rounded max-h-[150px] overflow-y-auto">{clip.text}</p>
                        </div>
                      )}

                      <div className="flex items-center gap-2">
                        <div className="inline-flex items-stretch h-8 rounded-md border border-input bg-background shadow-xs overflow-hidden">
                          <button
                            type="button"
                            onClick={() => handleDownloadClip(clip)}
                            className="inline-flex items-center gap-1.5 px-3 text-sm font-medium hover:bg-accent transition-colors focus-visible:outline-none focus-visible:bg-accent"
                          >
                            <Download className="w-4 h-4" />
                            Download
                          </button>
                          <Select value={exportPreset} onValueChange={setExportPreset}>
                            <SelectTrigger
                              size="sm"
                              aria-label="Download format"
                              className="h-8 min-w-[112px] rounded-none border-0 border-l border-input shadow-none focus-visible:ring-0 focus-visible:border-input bg-transparent"
                            >
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent align="end">
                              <SelectItem value="original">Original</SelectItem>
                              <SelectItem value="tiktok">TikTok</SelectItem>
                              <SelectItem value="reels">Reels</SelectItem>
                              <SelectItem value="shorts">Shorts</SelectItem>
                            </SelectContent>
                          </Select>
                        </div>

                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => router.push(`/tasks/${params.id}/edit`)}
                        >
                          <Scissors className="w-4 h-4" />
                          Edit
                        </Button>

                        <Button
                          size="sm"
                          variant="ghost"
                          aria-label="Delete clip"
                          className="ml-auto text-red-600 hover:text-red-700 hover:bg-red-50"
                          onClick={() => setDeletingClipId(clip.id)}
                        >
                          <Trash2 className="w-4 h-4" />
                        </Button>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        )}
      </div>

      {/* Delete Task Confirmation Dialog */}
      <AlertDialog open={showDeleteDialog} onOpenChange={setShowDeleteDialog}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete Generation</AlertDialogTitle>
            <AlertDialogDescription>
              Are you sure you want to delete this generation? This will permanently delete all clips and cannot be
              undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={isDeleting}>Cancel</AlertDialogCancel>
            <AlertDialogAction onClick={handleDeleteTask} disabled={isDeleting} className="bg-red-600 hover:bg-red-700">
              {isDeleting ? "Deleting..." : "Delete"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      {/* Delete Clip Confirmation Dialog */}
      <AlertDialog open={!!deletingClipId} onOpenChange={(open) => !open && setDeletingClipId(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete Clip</AlertDialogTitle>
            <AlertDialogDescription>
              Are you sure you want to delete this clip? This action cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => deletingClipId && handleDeleteClip(deletingClipId)}
              className="bg-red-600 hover:bg-red-700"
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
