import React from "react";

interface ChatMessageProps {
  msg: {
    role: string;
    content: string;
    citations?: any[];
    confidence_score?: number;
    is_grounded?: boolean;
  };
}

export function ChatMessage({ msg }: ChatMessageProps) {
  return (
    <div className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}>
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
                  Confidence: {msg.confidence_score.toFixed(1)}%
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
  );
}
