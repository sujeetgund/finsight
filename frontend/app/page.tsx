import { ChatInterface } from "@/components/chat/chat-interface";

export default function ChatPage() {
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
      <ChatInterface />
    </div>
  );
}
