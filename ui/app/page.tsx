"use client";

import { useState } from "react";
import { Thread } from "@/components/thread";
import { ThreadList } from "@/components/thread-list";
import { Button } from "@/components/ui/button";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

export default function Home() {
  const [sidebarOpen, setSidebarOpen] = useState(true);

  return (
    <main className="flex h-dvh overflow-hidden bg-background">
      {/* ── Sidebar ── */}
      <aside
        className={`hidden md:flex flex-col border-r bg-muted/20 overflow-hidden transition-all duration-300 ease-in-out shrink-0 ${
          sidebarOpen ? "w-80" : "w-12"
        }`}
      >
        <div
          className={`flex items-center h-12 border-b shrink-0 gap-2 ${
            sidebarOpen ? "px-4 justify-between" : "px-2 justify-center"
          }`}
        >
          {sidebarOpen && (
            <span className="text-sm font-semibold text-foreground/70 tracking-wide truncate">
              共立 RAG
            </span>
          )}
          <Button
            variant="ghost"
            size="icon"
            className="h-8 w-8 shrink-0"
            onClick={() => setSidebarOpen((v) => !v)}
            aria-label={sidebarOpen ? "Close sidebar" : "Open sidebar"}
          >
            {sidebarOpen ? (
              <PanelLeftClose className="size-4" />
            ) : (
              <PanelLeftOpen className="size-4" />
            )}
          </Button>
        </div>
        {sidebarOpen && (
          <div className="flex-1 overflow-y-auto p-2">
            <ThreadList />
          </div>
        )}
      </aside>

      {/* ── Chat area ── */}
      <div className="flex-[2] min-w-0 overflow-hidden">
        <Thread />
      </div>
    </main>
  );
}
