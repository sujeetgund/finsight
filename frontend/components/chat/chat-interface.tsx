"use client";

import { useState, useRef, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ChatMessage } from "./chat-message";

export function ChatInterface() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [chatHistory, setChatHistory] = useState<{ role: string; content: string; citations?: any[]; confidence_score?: number; is_grounded?: boolean }[]>([]);
  
  // Auto-scroll ref
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [chatHistory, loading]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    const userMessage = query.trim();
    setQuery("");
    setChatHistory((prev) => [...prev, { role: "user", content: userMessage }]);
    setLoading(true);

    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
      const res = await fetch(`${apiUrl}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: userMessage }),
      });

      if (!res.ok) {
        throw new Error("Failed to fetch answer");
      }
      
      const reader = res.body?.getReader();
      const decoder = new TextDecoder("utf-8");
      
      if (!reader) throw new Error("No reader available");
      
      let buffer = "";
      
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        
        buffer += decoder.decode(value, { stream: true });
        
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";
        
        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const dataStr = line.slice(6); // remove "data: "
            try {
              const data = JSON.parse(dataStr);
              
              if (data.type === "meta") {
                setLoading(false); // Stop the primary loading skeleton once we start receiving
                setChatHistory((prev) => [
                  ...prev,
                  { 
                    role: "assistant", 
                    content: "", 
                    citations: data.citations, 
                    confidence_score: data.confidence_score,
                  },
                ]);
              } else if (data.type === "chunk") {
                setChatHistory((prev) => {
                  const newHistory = [...prev];
                  if (newHistory.length > 0 && newHistory[newHistory.length - 1].role === "assistant") {
                    const lastMsg = newHistory[newHistory.length - 1];
                    newHistory[newHistory.length - 1] = {
                      ...lastMsg,
                      content: lastMsg.content + data.content
                    };
                  }
                  return newHistory;
                });
              } else if (data.type === "guard") {
                setChatHistory((prev) => {
                  const newHistory = [...prev];
                  if (newHistory.length > 0 && newHistory[newHistory.length - 1].role === "assistant") {
                    const lastMsg = newHistory[newHistory.length - 1];
                    newHistory[newHistory.length - 1] = {
                      ...lastMsg,
                      is_grounded: data.is_grounded
                    };
                  }
                  return newHistory;
                });
              } else if (data.type === "error") {
                setChatHistory((prev) => {
                  const newHistory = [...prev];
                  if (newHistory.length > 0 && newHistory[newHistory.length - 1].role === "assistant") {
                    const lastMsg = newHistory[newHistory.length - 1];
                    newHistory[newHistory.length - 1] = {
                      ...lastMsg,
                      content: lastMsg.content + "\n[Error: " + data.content + "]"
                    };
                  }
                  return newHistory;
                });
              }
            } catch (e) {
              console.error("Error parsing JSON chunk:", e);
            }
          }
        }
      }
    } catch (error) {
      console.error(error);
      setChatHistory((prev) => [
        ...prev,
        { role: "assistant", content: "Sorry, I encountered an error. Please try again." },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex-1 overflow-hidden flex flex-col p-8 max-w-[1440px] mx-auto w-full">
      <ScrollArea className="flex-1 min-h-0 pr-4">
        {chatHistory.length === 0 ? (
          <div className="flex flex-col h-full items-center justify-center text-center mt-32">
            <h2 className="text-4xl md:text-5xl font-bold uppercase tracking-normal mb-6 max-w-2xl leading-tight">
              THE ULTIMATE FINANCIAL DOCUMENT INTELLIGENCE.
            </h2>
            <p className="text-[#bbbbbb] font-light max-w-xl text-lg">
              Enter your query below to analyze the ingested 10-K filings. The system will retrieve 
              relevant context and provide grounded answers with exact source citations.
            </p>
          </div>
        ) : (
          <div className="flex flex-col gap-12 pb-8">
            {chatHistory.map((msg, index) => (
              <ChatMessage key={index} msg={msg} />
            ))}
            {loading && (
              <div className="flex flex-col items-start animate-pulse">
                <div className="bg-[#000000] text-[#7e7e7e] font-light uppercase tracking-[1px] text-xs flex items-center gap-3">
                  <div className="flex h-2 w-4">
                    <div className="flex-1 bg-[#0066b1]"></div>
                    <div className="flex-1 bg-[#1c69d4]"></div>
                    <div className="flex-1 bg-[#e22718]"></div>
                  </div>
                  Processing your inquiry...
                </div>
                {/* Skeleton Loader */}
                <div className="mt-4 space-y-2 w-full max-w-[85%]">
                  <div className="h-4 bg-[#1a1a1a] rounded-none w-3/4"></div>
                  <div className="h-4 bg-[#1a1a1a] rounded-none w-full"></div>
                  <div className="h-4 bg-[#1a1a1a] rounded-none w-5/6"></div>
                </div>
              </div>
            )}
            <div ref={scrollRef} />
          </div>
        )}
      </ScrollArea>

      {/* Input Area */}
      <div className="pt-8 mt-4 shrink-0">
        <form onSubmit={handleSubmit} className="flex gap-4">
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="ASK ABOUT REVENUE, RISK FACTORS, OR STRATEGY..."
            className="flex-1 bg-[#1a1a1a] border border-[#3c3c3c] text-[#ffffff] rounded-none h-14 px-4 focus-visible:ring-1 focus-visible:ring-[#ffffff] placeholder:text-[#7e7e7e] placeholder:uppercase placeholder:tracking-[1.5px] placeholder:text-xs placeholder:font-bold"
            disabled={loading}
          />
          <Button 
            type="submit" 
            disabled={loading || !query.trim()}
            className="rounded-none h-14 px-10 border border-transparent bg-[#ffffff] text-[#000000] hover:bg-transparent hover:border-[#ffffff] hover:text-[#ffffff]"
          >
            SEND INQUIRY
          </Button>
        </form>
      </div>
    </div>
  );
}
