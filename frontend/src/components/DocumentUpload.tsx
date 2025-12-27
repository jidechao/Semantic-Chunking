import { useState, useCallback, useRef } from 'react';
import { useDropzone } from 'react-dropzone';
import { Upload, X, Loader2, CheckCircle, AlertCircle, Settings, FileText, Trash2 } from 'lucide-react';
import { uploadDocumentAsync, connectDocumentProgress, ProgressMessage } from '../services/api';

interface Props {
  onSuccess: () => void;
}

interface ChunkingConfig {
  max_chunk_size: number;
  init_threshold: number;
  new_sentence_threshold: number;
  drift_band: number;
  overlap_ratio: number;
  enable_window_resampling: boolean;
  window_ranges: string;
}

// Batch upload state for each file
interface FileUploadState {
  id: string;
  file: File;
  docId: string | null;
  status: 'pending' | 'uploading' | 'processing' | 'completed' | 'failed';
  progress: number;
  stageName: string;
  message: string;
  error: string | null;
  chunkCount: number;
}

const STATUS_ICONS: Record<FileUploadState['status'], React.ReactNode> = {
  pending: <div className="w-5 h-5 rounded-full bg-surface-200" />,
  uploading: <Loader2 className="w-5 h-5 text-blue-500 animate-spin" />,
  processing: <Loader2 className="w-5 h-5 text-primary-500 animate-spin" />,
  completed: <CheckCircle className="w-5 h-5 text-green-500" />,
  failed: <AlertCircle className="w-5 h-5 text-red-500" />,
};

export default function DocumentUpload({ onSuccess }: Props) {
  const [showConfig, setShowConfig] = useState(false);
  const [config, setConfig] = useState<ChunkingConfig>({
    max_chunk_size: 512,
    init_threshold: 0.8,
    new_sentence_threshold: 0.85,
    drift_band: 0.2,
    overlap_ratio: 0.2,
    enable_window_resampling: true,
    window_ranges: '0-0.5,0.25-0.75,0.5-1.0',
  });
  
  // Batch upload queue
  const [uploadQueue, setUploadQueue] = useState<FileUploadState[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const wsCloseRefs = useRef<Map<string, () => void>>(new Map());
  
  // Generate unique ID for each file
  const generateFileId = () => Math.random().toString(36).substring(2, 10);
  
  // Add files to queue (before upload)
  const addFilesToQueue = useCallback((files: File[]) => {
    const newItems: FileUploadState[] = files.map(file => ({
      id: generateFileId(),
      file,
      docId: null,
      status: 'pending',
      progress: 0,
      stageName: '',
      message: '等待上传',
      error: null,
      chunkCount: 0,
    }));
    setUploadQueue(prev => [...prev, ...newItems]);
  }, []);
  
  // Remove file from queue
  const removeFromQueue = useCallback((id: string) => {
    // Close WebSocket if exists
    const close = wsCloseRefs.current.get(id);
    if (close) {
      close();
      wsCloseRefs.current.delete(id);
    }
    setUploadQueue(prev => prev.filter(item => item.id !== id));
  }, []);
  
  // Update a specific file's state
  const updateFileState = useCallback((id: string, updates: Partial<FileUploadState>) => {
    setUploadQueue(prev => prev.map(item => 
      item.id === id ? { ...item, ...updates } : item
    ));
  }, []);
  
  // Start uploading all pending files in parallel
  const startUpload = useCallback(async () => {
    const pendingFiles = uploadQueue.filter(f => f.status === 'pending');
    if (pendingFiles.length === 0) return;
    
    setIsUploading(true);
    
    // Process all files in parallel
    const uploadPromises = pendingFiles.map(async (fileState) => {
      const { id, file } = fileState;
      
      try {
        // Mark as uploading
        updateFileState(id, { status: 'uploading', message: '正在上传...' });
        
        // Upload file
        const response = await uploadDocumentAsync(file, config);
        
        // Update with doc_id and mark as processing
        updateFileState(id, { 
          docId: response.doc_id, 
          status: 'processing',
          message: '正在处理...'
        });
        
        // Connect WebSocket for progress
        return new Promise<void>((resolve) => {
          const { close } = connectDocumentProgress(response.doc_id, {
            onProgress: (prog: ProgressMessage) => {
              updateFileState(id, {
                progress: prog.progress,
                stageName: prog.stage_name,
                message: prog.message,
              });
            },
            onComplete: (prog: ProgressMessage) => {
              updateFileState(id, {
                status: 'completed',
                progress: 100,
                stageName: prog.stage_name,
                message: `完成 - ${prog.chunk_count} 个块`,
                chunkCount: prog.chunk_count,
              });
              wsCloseRefs.current.delete(id);
              resolve();
            },
            onError: (error: string) => {
              updateFileState(id, {
                status: 'failed',
                error,
                message: error,
              });
              wsCloseRefs.current.delete(id);
              resolve();
            },
            onClose: () => {
              wsCloseRefs.current.delete(id);
            },
          });
          
          wsCloseRefs.current.set(id, close);
        });
        
      } catch (error) {
        updateFileState(id, {
          status: 'failed',
          error: error instanceof Error ? error.message : '上传失败',
          message: error instanceof Error ? error.message : '上传失败',
        });
      }
    });
    
    // Wait for all uploads to complete
    await Promise.all(uploadPromises);
    
    setIsUploading(false);
    onSuccess();
  }, [uploadQueue, config, updateFileState, onSuccess]);
  
  // Cancel all uploads
  const cancelAllUploads = useCallback(() => {
    // Close all WebSocket connections
    wsCloseRefs.current.forEach(close => close());
    wsCloseRefs.current.clear();
    
    // Reset queue to only keep failed/completed for reference, or clear all
    setUploadQueue([]);
    setIsUploading(false);
  }, []);
  
  // Clear completed/failed items
  const clearFinished = useCallback(() => {
    setUploadQueue(prev => prev.filter(f => f.status !== 'completed' && f.status !== 'failed'));
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop: addFilesToQueue,
    accept: {
      'application/pdf': ['.pdf'],
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
      'text/html': ['.html', '.htm'],
      'text/markdown': ['.md', '.markdown'],
      'text/plain': ['.txt'],
    },
    disabled: isUploading,
  });
  
  // Calculate overall progress
  const totalFiles = uploadQueue.length;
  const completedFiles = uploadQueue.filter(f => f.status === 'completed').length;
  const failedFiles = uploadQueue.filter(f => f.status === 'failed').length;
  const processingFiles = uploadQueue.filter(f => f.status === 'processing' || f.status === 'uploading').length;
  const pendingFiles = uploadQueue.filter(f => f.status === 'pending').length;
  const overallProgress = totalFiles > 0 ? ((completedFiles + failedFiles) / totalFiles) * 100 : 0;
  
  const hasQueue = uploadQueue.length > 0;
  const hasFinished = completedFiles > 0 || failedFiles > 0;
  const allDone = pendingFiles === 0 && processingFiles === 0 && hasQueue;

  return (
    <div className="glass rounded-2xl p-6">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-surface-900">上传文档</h2>
        <button
          onClick={() => setShowConfig(!showConfig)}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all ${
            showConfig 
              ? 'bg-primary-100 text-primary-700' 
              : 'text-surface-600 hover:bg-surface-100'
          }`}
        >
          <Settings className="w-4 h-4" />
          分块配置
        </button>
      </div>

      {/* Chunking Config Panel */}
      {showConfig && (
        <div className="mb-4 p-4 bg-surface-50 rounded-xl border border-surface-200 animate-fade-in">
          <h3 className="text-sm font-medium text-surface-700 mb-3">语义分块参数</h3>
          <div className="grid grid-cols-3 gap-4">
            <div>
              <label className="block text-xs text-surface-500 mb-1">最大块大小 (tokens)</label>
              <input
                type="number"
                value={config.max_chunk_size}
                onChange={(e) => setConfig(prev => ({ ...prev, max_chunk_size: parseInt(e.target.value) || 512 }))}
                className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                min={64}
                max={2048}
              />
            </div>
            <div>
              <label className="block text-xs text-surface-500 mb-1">初始阈值</label>
              <input
                type="number"
                value={config.init_threshold}
                onChange={(e) => setConfig(prev => ({ ...prev, init_threshold: parseFloat(e.target.value) || 0.8 }))}
                className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                min={0.5}
                max={1}
                step={0.05}
              />
            </div>
            <div>
              <label className="block text-xs text-surface-500 mb-1">新句子阈值</label>
              <input
                type="number"
                value={config.new_sentence_threshold}
                onChange={(e) => setConfig(prev => ({ ...prev, new_sentence_threshold: parseFloat(e.target.value) || 0.85 }))}
                className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                min={0.5}
                max={1}
                step={0.05}
              />
            </div>
          </div>
          <div className="grid grid-cols-3 gap-4 mt-4">
            <div>
              <label className="block text-xs text-surface-500 mb-1">漂移带 drift_band</label>
              <input
                type="number"
                value={config.drift_band}
                onChange={(e) => setConfig(prev => ({ ...prev, drift_band: parseFloat(e.target.value) || 0.2 }))}
                className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                min={0.05}
                max={0.5}
                step={0.05}
              />
              <p className="text-[11px] text-surface-400 mt-1">越小越严格，越能抑制语义漂移</p>
            </div>
            <div>
              <label className="block text-xs text-surface-500 mb-1">相邻块重叠 overlap_ratio</label>
              <input
                type="number"
                value={config.overlap_ratio}
                onChange={(e) => setConfig(prev => ({ ...prev, overlap_ratio: parseFloat(e.target.value) || 0.2 }))}
                className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                min={0}
                max={0.5}
                step={0.05}
              />
              <p className="text-[11px] text-surface-400 mt-1">按 token 比例计算（建议 0.2）</p>
            </div>
            <div className="flex items-end">
              <label className="flex items-center gap-2 text-sm text-surface-700 select-none">
                <input
                  type="checkbox"
                  checked={config.enable_window_resampling}
                  onChange={(e) => setConfig(prev => ({ ...prev, enable_window_resampling: e.target.checked }))}
                  className="w-4 h-4 accent-primary-600"
                />
                启用滑动窗口重采样
              </label>
            </div>
          </div>
          <div className="mt-4">
            <label className="block text-xs text-surface-500 mb-1">window_ranges（逗号分隔，0~1）</label>
            <input
              type="text"
              value={config.window_ranges}
              onChange={(e) => setConfig(prev => ({ ...prev, window_ranges: e.target.value }))}
              className="w-full px-3 py-2 rounded-lg border border-surface-200 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500 font-mono"
              placeholder="0-0.5,0.25-0.75,0.5-1.0"
            />
            <p className="text-[11px] text-surface-400 mt-1">例如：0-0.5,0.25-0.75,0.5-1.0</p>
          </div>
          <p className="mt-2 text-xs text-surface-400">
            提示：阈值越高分块越细；drift_band 越小越能抑制"远亲混入"；开启窗口重采样可改善长距离依赖
          </p>
        </div>
      )}

      {/* Dropzone */}
      <div
        {...getRootProps()}
        className={`relative border-2 border-dashed rounded-xl p-6 text-center transition-all cursor-pointer ${
          isDragActive
            ? 'border-primary-400 bg-primary-50'
            : isUploading
            ? 'border-surface-300 bg-surface-50 cursor-not-allowed opacity-60'
            : 'border-surface-300 hover:border-primary-400 hover:bg-primary-50/50'
        }`}
      >
        <input {...getInputProps()} />
        
        <div className="flex flex-col items-center">
          <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-primary-100 to-accent-100 flex items-center justify-center mb-3">
            <Upload className="w-7 h-7 text-primary-600" />
          </div>
          <p className="text-surface-700 font-medium">
            {isDragActive ? '释放文件以添加' : '拖拽文件到此处，或点击选择'}
          </p>
          <p className="text-sm text-surface-400 mt-1">
            支持 PDF, Word, HTML, Markdown, TXT · 可选择多个文件
          </p>
        </div>
      </div>

      {/* Upload Queue */}
      {hasQueue && (
        <div className="mt-4 space-y-3 animate-fade-in">
          {/* Overall Progress */}
          {isUploading && (
            <div className="p-3 bg-primary-50 rounded-xl">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-medium text-primary-700">
                  正在处理 {processingFiles} 个文件
                </span>
                <span className="text-sm text-primary-600">
                  已完成 {completedFiles}/{totalFiles}
                </span>
              </div>
              <div className="h-2 bg-primary-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-primary-500 to-primary-600 transition-all duration-300"
                  style={{ width: `${overallProgress}%` }}
                />
              </div>
            </div>
          )}
          
          {/* File List */}
          <div className="space-y-2 max-h-60 overflow-y-auto">
            {uploadQueue.map((item) => (
              <div
                key={item.id}
                className={`flex items-center gap-3 p-3 rounded-lg border transition-all ${
                  item.status === 'completed'
                    ? 'bg-green-50 border-green-200'
                    : item.status === 'failed'
                    ? 'bg-red-50 border-red-200'
                    : item.status === 'processing' || item.status === 'uploading'
                    ? 'bg-blue-50 border-blue-200'
                    : 'bg-surface-50 border-surface-200'
                }`}
              >
                {/* Status Icon */}
                <div className="flex-shrink-0">
                  {STATUS_ICONS[item.status]}
                </div>
                
                {/* File Info */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <FileText className="w-4 h-4 text-surface-400 flex-shrink-0" />
                    <span className="text-sm font-medium text-surface-700 truncate">
                      {item.file.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 mt-0.5">
                    {(item.status === 'processing' || item.status === 'uploading') && (
                      <div className="flex-1 max-w-32">
                        <div className="h-1 bg-blue-100 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-blue-500 transition-all duration-300"
                            style={{ width: `${item.progress}%` }}
                          />
                        </div>
                      </div>
                    )}
                    <span className={`text-xs truncate ${
                      item.status === 'failed' ? 'text-red-600' : 'text-surface-500'
                    }`}>
                      {item.message}
                    </span>
                  </div>
                </div>
                
                {/* Actions */}
                {(item.status === 'pending' || item.status === 'completed' || item.status === 'failed') && (
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      removeFromQueue(item.id);
                    }}
                    className="p-1.5 text-surface-400 hover:text-red-500 hover:bg-red-50 rounded-lg transition-colors"
                  >
                    <X className="w-4 h-4" />
                  </button>
                )}
              </div>
            ))}
          </div>
          
          {/* Action Buttons */}
          <div className="flex items-center gap-3 pt-2">
            {pendingFiles > 0 && !isUploading && (
              <button
                onClick={startUpload}
                className="flex-1 py-2.5 px-4 bg-gradient-to-r from-primary-500 to-primary-600 text-white font-medium rounded-xl hover:from-primary-600 hover:to-primary-700 transition-all shadow-sm"
              >
                开始上传 ({pendingFiles} 个文件)
              </button>
            )}
            
            {isUploading && (
              <button
                onClick={cancelAllUploads}
                className="flex-1 py-2.5 px-4 bg-red-50 text-red-600 font-medium rounded-xl hover:bg-red-100 transition-colors"
              >
                取消全部
              </button>
            )}
            
            {allDone && (
              <>
                <button
                  onClick={clearFinished}
                  className="flex items-center gap-2 py-2.5 px-4 bg-surface-100 text-surface-600 font-medium rounded-xl hover:bg-surface-200 transition-colors"
                >
                  <Trash2 className="w-4 h-4" />
                  清除列表
                </button>
                <div className="flex-1 text-right">
                  <span className="text-sm text-green-600 font-medium">
                    ✓ {completedFiles} 个成功
                  </span>
                  {failedFiles > 0 && (
                    <span className="text-sm text-red-600 font-medium ml-2">
                      ✗ {failedFiles} 个失败
                    </span>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
