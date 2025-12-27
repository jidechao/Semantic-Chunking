import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { Send, Loader2, Bot, User, FileText, Sparkles, History, ExternalLink } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import { chatStream, SearchResult, ChatMessage, ChatMode } from '../services/api';
import PdfPreview from './PdfPreview';

interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: SearchResult[];
  isStreaming?: boolean;
}

// Component to render content with clickable citation references [1], [2], etc.
interface CitationContentProps {
  content: string;
  sources?: SearchResult[];
  onCitationClick?: (index: number) => void;
}

function CitationContent({ content, sources, onCitationClick }: CitationContentProps) {
  // Parse content and replace [1], [2], etc. with clickable badges
  const renderWithCitations = useMemo(() => {
    if (!content) return null;
    
    // Split content by citation pattern [1], [2], [1][2], etc.
    const parts = content.split(/(\[\d+\])/g);
    
    return parts.map((part, idx) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (match) {
        const citationNum = parseInt(match[1], 10);
        const sourceIndex = citationNum - 1;
        const hasSource = sources && sourceIndex >= 0 && sourceIndex < sources.length;
        
        return (
          <button
            key={idx}
            onClick={() => hasSource && onCitationClick?.(sourceIndex)}
            className={`inline-flex items-center justify-center min-w-[1.25rem] h-5 px-1 mx-0.5 text-xs font-medium rounded ${
              hasSource
                ? 'bg-primary-100 text-primary-700 hover:bg-primary-200 cursor-pointer'
                : 'bg-surface-200 text-surface-500 cursor-default'
            } transition-colors`}
            title={hasSource ? `查看来源 ${citationNum}: ${sources![sourceIndex].filename}` : `来源 ${citationNum}`}
          >
            {citationNum}
          </button>
        );
      }
      
      // For non-citation parts, render as markdown
      return part ? (
        <ReactMarkdown key={idx} components={{
          p: ({ children }) => <span>{children}</span>,
        }}>{part}</ReactMarkdown>
      ) : null;
    });
  }, [content, sources, onCitationClick]);
  
  return <div className="prose prose-sm max-w-none inline">{renderWithCitations}</div>;
}

interface PreviewState {
  docId: string;
  filename: string;
  highlightText?: string;
}

export default function ChatPanel() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [streamingContent, setStreamingContent] = useState('');
  const [showSources, setShowSources] = useState<number | null>(null);
  const [historySummary, setHistorySummary] = useState<string>('');
  const [pdfPreview, setPdfPreview] = useState<PreviewState | null>(null);
  const [chatMode, setChatMode] = useState<ChatMode | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  
  const openPdfPreview = (source: SearchResult) => {
    // Only open preview for PDF files
    if (source.filename.toLowerCase().endsWith('.pdf')) {
      setPdfPreview({
        docId: source.doc_id,
        filename: source.filename,
        // Pass full content for better text matching and highlighting
        highlightText: source.content
      });
    }
  };
  
  // Handle citation click - expand sources and scroll to the specific source
  const handleCitationClick = (messageIndex: number, sourceIndex: number) => {
    // Expand sources panel for this message
    setShowSources(messageIndex);
    
    // After a short delay, scroll to the specific source
    setTimeout(() => {
      const sourceElement = document.getElementById(`source-${messageIndex}-${sourceIndex}`);
      if (sourceElement) {
        sourceElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
        // Highlight effect
        sourceElement.classList.add('ring-2', 'ring-primary-500', 'ring-offset-2');
        setTimeout(() => {
          sourceElement.classList.remove('ring-2', 'ring-primary-500', 'ring-offset-2');
        }, 2000);
      }
    }, 100);
  };

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, streamingContent, scrollToBottom]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const question = input.trim();
    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: question }]);
    setLoading(true);
    setStreamingContent('');
    setChatMode(null);  // Reset mode for new request

    // Build history from previous messages (excluding the just-added user message)
    const history: ChatMessage[] = messages.map(m => ({
      role: m.role,
      content: m.content
    }));

    let accumulatedContent = '';
    let receivedSources: SearchResult[] = [];

    try {
      await chatStream(
        question,
        5,
        undefined,
        // onToken - append each token to the streaming content
        (token: string) => {
          accumulatedContent += token;
          setStreamingContent(accumulatedContent);
        },
        // onSources - receive sources at the end
        (sources: SearchResult[]) => {
          receivedSources = sources;
        },
        // onDone - finalize the message
        () => {
          setMessages(prev => [...prev, {
            role: 'assistant',
            content: accumulatedContent,
            sources: receivedSources,
          }]);
          setStreamingContent('');
          setLoading(false);
        },
        // onError - handle errors
        (error: string) => {
          setMessages(prev => [...prev, {
            role: 'assistant',
            content: `抱歉，处理您的问题时出现错误: ${error}`,
          }]);
          setStreamingContent('');
          setLoading(false);
        },
        // Pass history context
        history,
        historySummary,
        // onHistorySummary - update local summary when backend returns updated one
        (summary: string) => {
          setHistorySummary(summary);
        },
        // onMode - update chat mode (direct or rag)
        (mode: ChatMode) => {
          setChatMode(mode);
        }
      );
    } catch (error) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: '抱歉，处理您的问题时出现错误。请稍后重试。',
      }]);
      setStreamingContent('');
      setLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="glass rounded-2xl overflow-hidden flex flex-col" style={{ height: 'calc(100vh - 280px)' }}>
      {/* Chat Header */}
      <div className="px-6 py-4 border-b border-surface-200/50 bg-white/50">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
              <Sparkles className="w-5 h-5 text-white" />
            </div>
            <div>
              <h2 className="font-semibold text-surface-900">智能问答</h2>
              <p className="text-sm text-surface-500">基于语义分块的RAG检索增强生成</p>
            </div>
          </div>
          
          {/* History indicator & clear button */}
          <div className="flex items-center gap-2">
            {historySummary && (
              <div className="flex items-center gap-1 text-xs text-surface-500 bg-surface-100 px-2 py-1 rounded-lg">
                <History className="w-3 h-3" />
                <span>有历史摘要</span>
              </div>
            )}
            {messages.length > 0 && (
              <button
                onClick={() => {
                  setMessages([]);
                  setHistorySummary('');
                }}
                className="text-xs text-surface-500 hover:text-surface-700 px-2 py-1 rounded-lg hover:bg-surface-100 transition-colors"
              >
                清除对话
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-6 space-y-6">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-surface-400">
            <Bot className="w-16 h-16 mb-4 opacity-50" />
            <p className="text-lg">开始对话</p>
            <p className="text-sm mt-1">向我提问关于已上传文档的问题</p>
            <div className="mt-6 flex flex-wrap gap-2 justify-center max-w-md">
              {['这个文档的主要内容是什么？', '请总结文档的关键点', '文档中提到了哪些重要概念？'].map((q) => (
                <button
                  key={q}
                  onClick={() => setInput(q)}
                  className="px-4 py-2 bg-white rounded-xl text-sm text-surface-600 hover:bg-primary-50 hover:text-primary-600 transition-all border border-surface-200"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((message, index) => (
              <div
                key={index}
                className={`flex gap-4 animate-slide-up ${
                  message.role === 'user' ? 'flex-row-reverse' : ''
                }`}
              >
                {/* Avatar */}
                <div className={`w-10 h-10 rounded-xl flex items-center justify-center flex-shrink-0 ${
                  message.role === 'user'
                    ? 'bg-primary-500'
                    : 'bg-gradient-to-br from-primary-500 to-accent-500'
                }`}>
                  {message.role === 'user' ? (
                    <User className="w-5 h-5 text-white" />
                  ) : (
                    <Bot className="w-5 h-5 text-white" />
                  )}
                </div>

                {/* Message Content */}
                <div className={`flex-1 max-w-[80%] ${
                  message.role === 'user' ? 'text-right' : ''
                }`}>
                  <div className={`inline-block px-5 py-3 rounded-2xl ${
                    message.role === 'user'
                      ? 'bg-primary-500 text-white rounded-tr-sm'
                      : 'bg-white border border-surface-200 text-surface-800 rounded-tl-sm'
                  }`}>
                    {message.role === 'assistant' ? (
                      <CitationContent
                        content={message.content}
                        sources={message.sources}
                        onCitationClick={(sourceIndex) => handleCitationClick(index, sourceIndex)}
                      />
                    ) : (
                      <p>{message.content}</p>
                    )}
                  </div>

                  {/* Sources */}
                  {message.sources && message.sources.length > 0 && (
                    <div className="mt-2">
                      <button
                        onClick={() => setShowSources(showSources === index ? null : index)}
                        className="text-sm text-primary-600 hover:text-primary-700 flex items-center gap-1"
                      >
                        <FileText className="w-4 h-4" />
                        查看 {message.sources.length} 个来源
                      </button>
                      
                      {showSources === index && (
                        <div className="mt-2 space-y-2 animate-fade-in">
                          {message.sources.map((source, sIndex) => (
                            <div
                              key={sIndex}
                              id={`source-${index}-${sIndex}`}
                              className="p-3 bg-surface-50 rounded-xl text-sm border border-surface-100 hover:border-primary-200 transition-all duration-300"
                            >
                              <div className="flex items-center justify-between mb-1">
                                <div className="flex items-center gap-2 text-surface-500">
                                  {/* Citation badge */}
                                  <span className="flex items-center justify-center w-5 h-5 bg-primary-500 text-white text-xs font-bold rounded">
                                    {sIndex + 1}
                                  </span>
                                  <FileText className="w-4 h-4" />
                                  <span className="font-medium">{source.filename}</span>
                                  <span className="text-xs px-2 py-0.5 bg-surface-200 text-surface-700 rounded-full">
                                    Chunk #{source.chunk_index}
                                  </span>
                                  <span className="text-xs px-2 py-0.5 bg-primary-100 text-primary-700 rounded-full">
                                    相似度: {(source.score * 100).toFixed(1)}%
                                  </span>
                                </div>
                                {source.filename.toLowerCase().endsWith('.pdf') && (
                                  <button
                                    onClick={() => openPdfPreview(source)}
                                    className="flex items-center gap-1 text-xs text-primary-600 hover:text-primary-700 px-2 py-1 rounded hover:bg-primary-50 transition-colors"
                                  >
                                    <ExternalLink className="w-3 h-3" />
                                    查看原文
                                  </button>
                                )}
                              </div>
                              <p className="text-surface-600 line-clamp-3">{source.content}</p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))}
            
            {/* Streaming message */}
            {loading && streamingContent && (
              <div className="flex gap-4 animate-slide-up">
                <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center flex-shrink-0">
                  <Bot className="w-5 h-5 text-white" />
                </div>
                <div className="flex-1 max-w-[80%]">
                  <div className="inline-block px-5 py-3 rounded-2xl bg-white border border-surface-200 text-surface-800 rounded-tl-sm">
                    <CitationContent content={streamingContent} />
                    <span className="inline-block w-2 h-4 bg-primary-500 animate-pulse ml-1" />
                  </div>
                </div>
              </div>
            )}
            
            {/* Loading placeholder (before streaming starts) */}
            {loading && !streamingContent && (
              <div className="flex gap-4 animate-slide-up">
                <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
                  <Bot className="w-5 h-5 text-white" />
                </div>
                <div className="bg-white border border-surface-200 rounded-2xl rounded-tl-sm px-5 py-3">
                  <div className="flex items-center gap-2 text-surface-500">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>
                      {chatMode === 'direct' 
                        ? '正在思考...' 
                        : chatMode === 'rag' 
                          ? '正在检索文档...' 
                          : '正在处理...'}
                    </span>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input Area */}
      <div className="p-4 border-t border-surface-200/50 bg-white/50">
        <form onSubmit={handleSubmit} className="flex gap-3">
          <div className="flex-1 relative">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="输入您的问题... (Enter 发送, Shift+Enter 换行)"
              rows={1}
              className="w-full px-4 py-3 rounded-xl border border-surface-200 resize-none focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent"
              style={{ minHeight: '48px', maxHeight: '120px' }}
            />
          </div>
          <button
            type="submit"
            disabled={!input.trim() || loading}
            className="px-5 py-3 bg-gradient-to-r from-primary-500 to-primary-600 text-white rounded-xl font-medium hover:from-primary-600 hover:to-primary-700 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
          >
            {loading ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
          </button>
        </form>
      </div>
      
      {/* PDF Preview Modal */}
      {pdfPreview && (
        <PdfPreview
          docId={pdfPreview.docId}
          filename={pdfPreview.filename}
          highlightText={pdfPreview.highlightText}
          onClose={() => setPdfPreview(null)}
        />
      )}
    </div>
  );
}

