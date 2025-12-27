import { useState, useEffect } from 'react';
import { Loader2, Database, FileText, Hash, Type, ChevronDown, ChevronUp } from 'lucide-react';
import { listDocuments, getDocumentChunks, Document, Chunk } from '../services/api';

interface Props {
  docId: string | null;
  onSelectDoc: (docId: string) => void;
}

export default function ChunkViewer({ docId, onSelectDoc }: Props) {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [expandedChunk, setExpandedChunk] = useState<string | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<Document | null>(null);

  // Fetch documents list
  useEffect(() => {
    const fetchDocs = async () => {
      setLoading(true);
      try {
        const response = await listDocuments();
        setDocuments(response.documents);
        
        // Auto-select if docId is provided
        if (docId) {
          const doc = response.documents.find(d => d.doc_id === docId);
          if (doc) {
            setSelectedDoc(doc);
          }
        }
      } catch (error) {
        console.error('Failed to fetch documents:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchDocs();
  }, [docId]);

  // Fetch chunks when document is selected
  useEffect(() => {
    if (!selectedDoc) {
      setChunks([]);
      return;
    }

    const fetchChunks = async () => {
      setLoadingChunks(true);
      try {
        const response = await getDocumentChunks(selectedDoc.doc_id);
        setChunks(response.chunks);
      } catch (error) {
        console.error('Failed to fetch chunks:', error);
      } finally {
        setLoadingChunks(false);
      }
    };

    fetchChunks();
  }, [selectedDoc]);

  const handleDocSelect = (doc: Document) => {
    setSelectedDoc(doc);
    onSelectDoc(doc.doc_id);
    setExpandedChunk(null);
  };

  const getTokenColor = (tokenCount: number) => {
    if (tokenCount < 200) return 'bg-green-100 text-green-700';
    if (tokenCount < 400) return 'bg-yellow-100 text-yellow-700';
    return 'bg-orange-100 text-orange-700';
  };

  if (loading) {
    return (
      <div className="glass rounded-2xl p-12 flex flex-col items-center justify-center">
        <Loader2 className="w-8 h-8 text-primary-500 animate-spin mb-4" />
        <p className="text-surface-500">加载中...</p>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-4 gap-6">
      {/* Document Selector */}
      <div className="glass rounded-2xl p-4 h-fit">
        <h3 className="text-sm font-medium text-surface-500 mb-3 px-2">选择文档</h3>
        <div className="space-y-1">
          {documents.length === 0 ? (
            <p className="text-surface-400 text-sm px-2 py-4 text-center">暂无文档</p>
          ) : (
            documents.map((doc) => (
              <button
                key={doc.doc_id}
                onClick={() => handleDocSelect(doc)}
                className={`w-full text-left px-3 py-2.5 rounded-xl transition-all ${
                  selectedDoc?.doc_id === doc.doc_id
                    ? 'bg-primary-100 text-primary-700'
                    : 'hover:bg-surface-100 text-surface-700'
                }`}
              >
                <div className="flex items-center gap-2">
                  <FileText className="w-4 h-4 flex-shrink-0" />
                  <span className="truncate text-sm font-medium">{doc.filename}</span>
                </div>
                <div className="text-xs text-surface-400 mt-1 pl-6">
                  {doc.chunk_count} 个分块
                </div>
              </button>
            ))
          )}
        </div>
      </div>

      {/* Chunks Display */}
      <div className="col-span-3 glass rounded-2xl p-6">
        {!selectedDoc ? (
          <div className="h-96 flex flex-col items-center justify-center text-surface-400">
            <Database className="w-16 h-16 mb-4 opacity-50" />
            <p className="text-lg">选择文档查看分块</p>
            <p className="text-sm mt-1">点击左侧文档查看语义分块详情</p>
          </div>
        ) : loadingChunks ? (
          <div className="h-96 flex flex-col items-center justify-center">
            <Loader2 className="w-8 h-8 text-primary-500 animate-spin mb-4" />
            <p className="text-surface-500">加载分块数据...</p>
          </div>
        ) : (
          <>
            {/* Header */}
            <div className="flex items-center justify-between mb-6">
              <div>
                <h2 className="text-lg font-semibold text-surface-900">{selectedDoc.filename}</h2>
                <p className="text-sm text-surface-500 mt-1">
                  共 {chunks.length} 个语义分块 · 使用 Max-Min 算法生成
                </p>
              </div>
              <div className="flex gap-4 text-sm">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded bg-green-400" />
                  <span className="text-surface-500">&lt;200 tokens</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded bg-yellow-400" />
                  <span className="text-surface-500">200-400 tokens</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded bg-orange-400" />
                  <span className="text-surface-500">&gt;400 tokens</span>
                </div>
              </div>
            </div>

            {/* Chunks Grid */}
            <div className="space-y-4 max-h-[600px] overflow-y-auto pr-2">
              {chunks.map((chunk, index) => (
                <div
                  key={chunk.chunk_id}
                  className="chunk-card bg-white rounded-xl border border-surface-100 overflow-hidden animate-slide-up"
                  style={{ animationDelay: `${index * 30}ms` }}
                >
                  {/* Chunk Header */}
                  <div
                    className="flex items-center justify-between px-4 py-3 cursor-pointer hover:bg-surface-50 transition-colors"
                    onClick={() => setExpandedChunk(expandedChunk === chunk.chunk_id ? null : chunk.chunk_id)}
                  >
                    <div className="flex items-center gap-4">
                      <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-100 to-accent-100 flex items-center justify-center">
                        <span className="text-sm font-semibold text-primary-700">#{index + 1}</span>
                      </div>
                      <div className="flex items-center gap-3">
                        <span className={`px-2 py-1 rounded-full text-xs font-medium ${getTokenColor(chunk.token_count)}`}>
                          <Hash className="w-3 h-3 inline mr-1" />
                          {chunk.token_count} tokens
                        </span>
                        <span className="px-2 py-1 bg-surface-100 text-surface-600 rounded-full text-xs">
                          <Type className="w-3 h-3 inline mr-1" />
                          {chunk.sentence_count} 句
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {expandedChunk === chunk.chunk_id ? (
                        <ChevronUp className="w-5 h-5 text-surface-400" />
                      ) : (
                        <ChevronDown className="w-5 h-5 text-surface-400" />
                      )}
                    </div>
                  </div>

                  {/* Chunk Content */}
                  <div className={`transition-all duration-300 overflow-hidden ${
                    expandedChunk === chunk.chunk_id ? 'max-h-[500px]' : 'max-h-0'
                  }`}>
                    <div className="px-4 pb-4">
                      <div className="p-4 bg-surface-50 rounded-lg border border-surface-100">
                        <p className="text-surface-700 text-sm whitespace-pre-wrap leading-relaxed font-mono">
                          {chunk.content}
                        </p>
                      </div>
                    </div>
                  </div>

                  {/* Preview (when collapsed) */}
                  {expandedChunk !== chunk.chunk_id && (
                    <div className="px-4 pb-3">
                      <p className="text-surface-500 text-sm line-clamp-2">
                        {chunk.content}
                      </p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

