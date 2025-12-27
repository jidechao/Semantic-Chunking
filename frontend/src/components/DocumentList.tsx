import { useState, useEffect } from 'react';
import { FileText, Trash2, Eye, RefreshCw, Loader2, FileX } from 'lucide-react';
import { listDocuments, deleteDocument, Document } from '../services/api';

interface Props {
  onViewChunks: (docId: string) => void;
  onRefresh: () => void;
}

export default function DocumentList({ onViewChunks, onRefresh }: Props) {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState<string | null>(null);

  const fetchDocuments = async () => {
    setLoading(true);
    try {
      const response = await listDocuments();
      setDocuments(response.documents);
    } catch (error) {
      console.error('Failed to fetch documents:', error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  const handleDelete = async (docId: string) => {
    if (!confirm('确定要删除这个文档吗？')) return;
    
    setDeleting(docId);
    try {
      await deleteDocument(docId);
      setDocuments(prev => prev.filter(d => d.doc_id !== docId));
      onRefresh();
    } catch (error) {
      console.error('Failed to delete document:', error);
    } finally {
      setDeleting(null);
    }
  };

  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    return date.toLocaleString('zh-CN', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  };

  const getFileIcon = (fileType: string) => {
    const colors: Record<string, string> = {
      pdf: 'text-red-500 bg-red-50',
      docx: 'text-blue-500 bg-blue-50',
      doc: 'text-blue-500 bg-blue-50',
      html: 'text-orange-500 bg-orange-50',
      htm: 'text-orange-500 bg-orange-50',
      md: 'text-purple-500 bg-purple-50',
      markdown: 'text-purple-500 bg-purple-50',
      txt: 'text-surface-500 bg-surface-100',
    };
    return colors[fileType.toLowerCase()] || 'text-surface-500 bg-surface-100';
  };

  if (loading) {
    return (
      <div className="glass rounded-2xl p-12 flex flex-col items-center justify-center">
        <Loader2 className="w-8 h-8 text-primary-500 animate-spin mb-4" />
        <p className="text-surface-500">加载文档列表...</p>
      </div>
    );
  }

  return (
    <div className="glass rounded-2xl p-6">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-surface-900">
          文档列表
          <span className="ml-2 text-sm font-normal text-surface-400">
            ({documents.length} 个文档)
          </span>
        </h2>
        <button
          onClick={fetchDocuments}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm text-surface-600 hover:bg-surface-100 transition-all"
        >
          <RefreshCw className="w-4 h-4" />
          刷新
        </button>
      </div>

      {documents.length === 0 ? (
        <div className="py-12 flex flex-col items-center justify-center text-surface-400">
          <FileX className="w-16 h-16 mb-4 opacity-50" />
          <p className="text-lg">暂无文档</p>
          <p className="text-sm mt-1">上传文档开始使用语义分块</p>
        </div>
      ) : (
        <div className="space-y-3">
          {documents.map((doc, index) => (
            <div
              key={doc.doc_id}
              className="chunk-card bg-white rounded-xl p-4 border border-surface-100 animate-slide-up"
              style={{ animationDelay: `${index * 50}ms` }}
            >
              <div className="flex items-center gap-4">
                {/* File Icon */}
                <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${getFileIcon(doc.file_type)}`}>
                  <FileText className="w-6 h-6" />
                </div>

                {/* File Info */}
                <div className="flex-1 min-w-0">
                  <h3 className="font-medium text-surface-900 truncate">{doc.filename}</h3>
                  <div className="flex items-center gap-4 mt-1 text-sm text-surface-500">
                    <span className="uppercase">{doc.file_type}</span>
                    <span>·</span>
                    <span>{doc.chunk_count} 个分块</span>
                    <span>·</span>
                    <span>{formatDate(doc.created_at)}</span>
                  </div>
                </div>

                {/* Status Badge */}
                <div className={`px-3 py-1 rounded-full text-xs font-medium ${
                  doc.status === 'completed' 
                    ? 'bg-green-100 text-green-700'
                    : doc.status === 'processing'
                    ? 'bg-yellow-100 text-yellow-700'
                    : 'bg-red-100 text-red-700'
                }`}>
                  {doc.status === 'completed' ? '已完成' : 
                   doc.status === 'processing' ? '处理中' : '失败'}
                </div>

                {/* Actions */}
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => onViewChunks(doc.doc_id)}
                    className="p-2 rounded-lg text-surface-500 hover:text-primary-600 hover:bg-primary-50 transition-all"
                    title="查看分块"
                  >
                    <Eye className="w-5 h-5" />
                  </button>
                  <button
                    onClick={() => handleDelete(doc.doc_id)}
                    disabled={deleting === doc.doc_id}
                    className="p-2 rounded-lg text-surface-500 hover:text-red-600 hover:bg-red-50 transition-all disabled:opacity-50"
                    title="删除文档"
                  >
                    {deleting === doc.doc_id ? (
                      <Loader2 className="w-5 h-5 animate-spin" />
                    ) : (
                      <Trash2 className="w-5 h-5" />
                    )}
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

