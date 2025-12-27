import { useState, useEffect } from 'react';
import { FileText, MessageSquare, Database, Settings, Sparkles } from 'lucide-react';
import DocumentUpload from './components/DocumentUpload';
import DocumentList from './components/DocumentList';
import ChatPanel from './components/ChatPanel';
import ChunkViewer from './components/ChunkViewer';
import { healthCheck } from './services/api';

type Tab = 'documents' | 'chat' | 'chunks';

function App() {
  const [activeTab, setActiveTab] = useState<Tab>('documents');
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const health = await healthCheck();
        setIsConnected(health.milvus_connected);
      } catch {
        setIsConnected(false);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  const handleUploadSuccess = () => {
    setRefreshKey(prev => prev + 1);
  };

  const handleViewChunks = (docId: string) => {
    setSelectedDocId(docId);
    setActiveTab('chunks');
  };

  return (
    <div className="min-h-screen animated-gradient">
      {/* Header */}
      <header className="glass sticky top-0 z-50 border-b border-white/20">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
                <Sparkles className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-xl font-semibold text-surface-900">Semantic Chunking RAG</h1>
                <p className="text-sm text-surface-500">先Embedding再Chunking，让检索更精准</p>
              </div>
            </div>
            
            <div className="flex items-center gap-4">
              <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-sm ${
                isConnected 
                  ? 'bg-green-100 text-green-700' 
                  : 'bg-red-100 text-red-700'
              }`}>
                <div className={`w-2 h-2 rounded-full ${
                  isConnected ? 'bg-green-500' : 'bg-red-500'
                }`} />
                {isConnected ? 'Milvus 已连接' : 'Milvus 未连接'}
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="max-w-7xl mx-auto px-6 py-4">
        <div className="flex gap-2">
          <button
            onClick={() => setActiveTab('documents')}
            className={`flex items-center gap-2 px-5 py-2.5 rounded-xl font-medium transition-all ${
              activeTab === 'documents'
                ? 'bg-white text-primary-600 shadow-lg shadow-primary-500/20'
                : 'text-surface-600 hover:bg-white/50'
            }`}
          >
            <FileText className="w-5 h-5" />
            文档管理
          </button>
          <button
            onClick={() => setActiveTab('chat')}
            className={`flex items-center gap-2 px-5 py-2.5 rounded-xl font-medium transition-all ${
              activeTab === 'chat'
                ? 'bg-white text-primary-600 shadow-lg shadow-primary-500/20'
                : 'text-surface-600 hover:bg-white/50'
            }`}
          >
            <MessageSquare className="w-5 h-5" />
            智能问答
          </button>
          <button
            onClick={() => setActiveTab('chunks')}
            className={`flex items-center gap-2 px-5 py-2.5 rounded-xl font-medium transition-all ${
              activeTab === 'chunks'
                ? 'bg-white text-primary-600 shadow-lg shadow-primary-500/20'
                : 'text-surface-600 hover:bg-white/50'
            }`}
          >
            <Database className="w-5 h-5" />
            分块可视化
          </button>
        </div>
      </nav>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-6 pb-12">
        {activeTab === 'documents' && (
          <div className="space-y-6 animate-fade-in">
            <DocumentUpload onSuccess={handleUploadSuccess} />
            <DocumentList 
              key={refreshKey} 
              onViewChunks={handleViewChunks}
              onRefresh={() => setRefreshKey(prev => prev + 1)}
            />
          </div>
        )}

        {activeTab === 'chat' && (
          <div className="animate-fade-in">
            <ChatPanel />
          </div>
        )}

        {activeTab === 'chunks' && (
          <div className="animate-fade-in">
            <ChunkViewer 
              docId={selectedDocId} 
              onSelectDoc={setSelectedDocId}
            />
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-white/20 py-6 mt-12">
        <div className="max-w-7xl mx-auto px-6 text-center text-surface-500 text-sm">
          <p>基于 Max-Min 语义分块算法 · 使用通义千问作为Embedding和LLM · Milvus向量数据库</p>
        </div>
      </footer>
    </div>
  );
}

export default App;

