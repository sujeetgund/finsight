"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";

export default function ChatPage() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [chatHistory, setChatHistory] = useState<{ role: string; content: string; citations?: any[]; confidence_score?: number; is_grounded?: boolean }[]>([]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    const userMessage = query.trim();
    setQuery("");
    setChatHistory((prev) => [...prev, { role: "user", content: userMessage }]);
    setLoading(true);

    try {
      const res = await fetch("http://127.0.0.1:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: userMessage }),
      });

      if (!res.ok) {
        throw new Error("Failed to fetch answer");
      }

      const data = await res.json();
      setChatHistory((prev) => [
        ...prev,
        { 
          role: "assistant", 
          content: data.answer, 
          citations: data.citations, 
          confidence_score: data.confidence_score,
          is_grounded: data.is_grounded
        },
      ]);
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
    <div className="flex flex-col h-screen bg-[#000000] text-[#ffffff] font-sans selection:bg-[#0066b1] selection:text-white">
      {/* Top Nav - BMW M-Design */}
      <header className="h-16 flex items-center px-8 border-b border-[#3c3c3c] shrink-0 bg-[#000000]">
        <div className="flex items-center gap-4">
          <div className="flex h-4 w-6">
            <div className="flex-1 bg-[#0066b1]"></div>
            <div className="flex-1 bg-[#1c69d4]"></div>
            <div className="flex-1 bg-[#e22718]"></div>
          </div>
          <h1 className="font-bold uppercase tracking-[1.5px] text-lg">FinSight</h1>
        </div>
      </header>

      {/* Main Chat Area */}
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
                <div key={index} className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}>
                  <div 
                    className={`max-w-[85%] ${
                      msg.role === "user" 
                        ? "bg-[#1a1a1a] border border-[#3c3c3c] p-6 text-[#ffffff]" 
                        : "bg-[#000000] text-[#bbbbbb]"
                    }`}
                  >
                    <p className={`${msg.role === "user" ? "font-bold tracking-[0.5px]" : "font-light leading-relaxed whitespace-pre-wrap"}`}>
                      {msg.content}
                    </p>
                    
                    {(msg.citations && msg.citations.length > 0) && (
                      <div className="mt-6 pt-4 border-t border-[#3c3c3c] flex flex-col gap-3">
                        <div className="flex items-center gap-4">
                          <span className="text-[10px] font-bold uppercase tracking-[1.5px] text-[#ffffff]">
                            Source Citations:
                          </span>
                          {msg.confidence_score !== undefined && (
                            <span className="text-[10px] font-bold uppercase tracking-[1.5px] text-[#0066b1]">
                              Confidence: {msg.confidence_score}%
                            </span>
                          )}
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {msg.citations.map((c: any, i: number) => (
                            <span 
                              key={i} 
                              className="px-3 py-1.5 bg-[#0d0d0d] border border-[#3c3c3c] text-[11px] font-bold uppercase tracking-[1px] text-[#bbbbbb] hover:text-[#ffffff] hover:border-[#7e7e7e] transition-colors cursor-default"
                            >
                              {c.source} &middot; PAGE {c.page}
                            </span>
                          ))}
                        </div>
                        
                        {msg.is_grounded === false && (
                          <div className="mt-2 p-3 bg-[#f4b400]/10 border border-[#f4b400] flex items-center gap-3">
                            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#f4b400" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                              <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>
                              <path d="M12 9v4"/><path d="M12 17h.01"/>
                            </svg>
                            <span className="text-xs font-bold uppercase tracking-[1px] text-[#f4b400]">
                              WARNING: This answer may contain information not fully supported by the retrieved context.
                            </span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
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
                </div>
              )}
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
    </div>
  );
}
