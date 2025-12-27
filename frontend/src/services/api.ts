const API_BASE = '/api';

export interface Document {
  doc_id: string;
  filename: string;
  file_type: string;
  file_size: number;
  status: string;
  chunk_count: number;
  created_at: string;
}

export interface Chunk {
  chunk_id: string;
  content: string;
  token_count: number;
  sentence_count: number;
  start_index: number;
  end_index: number;
  similarity_score?: number;
}

export interface SearchResult {
  chunk_id: string;
  doc_id: string;
  filename: string;
  content: string;
  chunk_index: number;
  score: number;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatResponse {
  question: string;
  answer: string;
  sources: SearchResult[];
  history_summary?: string;
}

export interface UploadResponse {
  doc_id: string;
  filename: string;
  message: string;
  status: string;
}

export interface AsyncUploadResponse {
  doc_id: string;
  filename: string;
  status: string;
  message: string;
  websocket_url: string;
}

export interface ProgressMessage {
  doc_id: string;
  filename: string;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'not_found';
  stage: number;
  stage_name: string;
  progress: number;
  message: string;
  error: string | null;
  chunk_count: number;
}

// Upload document (async with WebSocket progress)
export async function uploadDocumentAsync(
  file: File,
  config?: {
    max_chunk_size?: number;
    init_threshold?: number;
    new_sentence_threshold?: number;
    drift_band?: number;
    overlap_ratio?: number;
    enable_window_resampling?: boolean;
    window_ranges?: string;
  }
): Promise<AsyncUploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  
  if (config?.max_chunk_size) {
    formData.append('max_chunk_size', config.max_chunk_size.toString());
  }
  if (config?.init_threshold) {
    formData.append('init_threshold', config.init_threshold.toString());
  }
  if (config?.new_sentence_threshold) {
    formData.append('new_sentence_threshold', config.new_sentence_threshold.toString());
  }
  if (config?.drift_band !== undefined) {
    formData.append('drift_band', config.drift_band.toString());
  }
  if (config?.overlap_ratio !== undefined) {
    formData.append('overlap_ratio', config.overlap_ratio.toString());
  }
  if (config?.enable_window_resampling !== undefined) {
    formData.append('enable_window_resampling', config.enable_window_resampling ? 'true' : 'false');
  }
  if (config?.window_ranges) {
    formData.append('window_ranges', config.window_ranges);
  }

  const response = await fetch(`${API_BASE}/documents/upload/async`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Upload failed');
  }

  return response.json();
}

// Connect to WebSocket for document processing progress
export function connectDocumentProgress(
  docId: string,
  callbacks: {
    onProgress: (progress: ProgressMessage) => void;
    onComplete: (progress: ProgressMessage) => void;
    onError: (error: string) => void;
    onClose?: () => void;
  }
): { close: () => void } {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/ws/documents/${docId}`;
  
  let ws: WebSocket | null = null;
  let pingInterval: number | null = null;
  let isClosed = false;
  
  const connect = () => {
    if (isClosed) return;
    
    ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
      console.log(`[WS] Connected to ${docId}`);
      // Start ping interval
      pingInterval = window.setInterval(() => {
        if (ws?.readyState === WebSocket.OPEN) {
          ws.send('ping');
        }
      }, 25000);
    };
    
    ws.onmessage = (event) => {
      // Handle pong
      if (event.data === 'pong' || event.data === 'ping') {
        return;
      }
      
      try {
        const data = JSON.parse(event.data) as ProgressMessage;
        
        if (data.status === 'completed') {
          callbacks.onComplete(data);
          close();
        } else if (data.status === 'failed') {
          callbacks.onError(data.error || data.message || '处理失败');
          close();
        } else if (data.status === 'not_found') {
          callbacks.onError('任务未找到');
          close();
        } else {
          callbacks.onProgress(data);
        }
      } catch (e) {
        console.error('[WS] Failed to parse message:', e);
      }
    };
    
    ws.onerror = (error) => {
      console.error('[WS] Error:', error);
    };
    
    ws.onclose = (event) => {
      console.log(`[WS] Closed: ${event.code}`);
      if (pingInterval) {
        clearInterval(pingInterval);
        pingInterval = null;
      }
      
      // Attempt reconnect if not intentionally closed
      if (!isClosed && event.code !== 1000) {
        console.log('[WS] Attempting reconnect in 2s...');
        setTimeout(connect, 2000);
      } else {
        callbacks.onClose?.();
      }
    };
  };
  
  const close = () => {
    isClosed = true;
    if (pingInterval) {
      clearInterval(pingInterval);
      pingInterval = null;
    }
    if (ws) {
      ws.close(1000);
      ws = null;
    }
  };
  
  connect();
  
  return { close };
}

// Upload document (sync - legacy)
export async function uploadDocument(
  file: File,
  config?: {
    max_chunk_size?: number;
    init_threshold?: number;
    new_sentence_threshold?: number;
    drift_band?: number;
    overlap_ratio?: number;
    enable_window_resampling?: boolean;
    window_ranges?: string;
  }
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  
  if (config?.max_chunk_size) {
    formData.append('max_chunk_size', config.max_chunk_size.toString());
  }
  if (config?.init_threshold) {
    formData.append('init_threshold', config.init_threshold.toString());
  }
  if (config?.new_sentence_threshold) {
    formData.append('new_sentence_threshold', config.new_sentence_threshold.toString());
  }
  if (config?.drift_band !== undefined) {
    formData.append('drift_band', config.drift_band.toString());
  }
  if (config?.overlap_ratio !== undefined) {
    formData.append('overlap_ratio', config.overlap_ratio.toString());
  }
  if (config?.enable_window_resampling !== undefined) {
    formData.append('enable_window_resampling', config.enable_window_resampling ? 'true' : 'false');
  }
  if (config?.window_ranges) {
    formData.append('window_ranges', config.window_ranges);
  }

  const response = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Upload failed');
  }

  return response.json();
}

// List documents
export async function listDocuments(): Promise<{ documents: Document[]; total: number }> {
  const response = await fetch(`${API_BASE}/documents`);
  
  if (!response.ok) {
    throw new Error('Failed to fetch documents');
  }

  return response.json();
}

// Get document chunks
export async function getDocumentChunks(docId: string): Promise<{ chunks: Chunk[]; total: number }> {
  const response = await fetch(`${API_BASE}/documents/${docId}/chunks`);
  
  if (!response.ok) {
    throw new Error('Failed to fetch chunks');
  }

  return response.json();
}

// Delete document
export async function deleteDocument(docId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/documents/${docId}`, {
    method: 'DELETE',
  });

  if (!response.ok) {
    throw new Error('Failed to delete document');
  }
}

// Search documents
export async function searchDocuments(
  query: string,
  topK: number = 5,
  docIds?: string[]
): Promise<{ results: SearchResult[]; total: number }> {
  const response = await fetch(`${API_BASE}/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      top_k: topK,
      doc_ids: docIds,
    }),
  });

  if (!response.ok) {
    throw new Error('Search failed');
  }

  return response.json();
}

// Chat with RAG
export async function chat(
  question: string,
  topK: number = 5,
  docIds?: string[]
): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: topK,
      doc_ids: docIds,
    }),
  });

  if (!response.ok) {
    throw new Error('Chat failed');
  }

  return response.json();
}

// Chat mode type
export type ChatMode = 'direct' | 'rag';

// Chat with streaming (SSE)
export async function chatStream(
  question: string,
  topK: number = 5,
  docIds?: string[],
  onToken: (token: string) => void,
  onSources: (sources: SearchResult[]) => void,
  onDone: () => void,
  onError: (error: string) => void,
  history?: ChatMessage[],
  historySummary?: string,
  onHistorySummary?: (summary: string) => void,
  onMode?: (mode: ChatMode) => void
): Promise<void> {
  try {
    const response = await fetch(`${API_BASE}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        top_k: topK,
        doc_ids: docIds,
        history: history,
        history_summary: historySummary,
      }),
    });

    if (!response.ok) {
      throw new Error('Chat stream failed');
    }

    const reader = response.body?.getReader();
    const decoder = new TextDecoder();

    if (!reader) {
      throw new Error('No reader available');
    }

    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      
      if (done) {
        onDone();
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      
      // Keep the last incomplete line in buffer
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6);
          
          if (data === '[DONE]') {
            onDone();
            return;
          }
          
          if (data.startsWith('[ERROR]')) {
            onError(data.slice(8));
            return;
          }
          
          if (data.startsWith('[SOURCES]')) {
            try {
              const sourcesJson = data.slice(9);
              const sources = JSON.parse(sourcesJson) as SearchResult[];
              onSources(sources);
            } catch (e) {
              console.error('Failed to parse sources:', e);
            }
            continue;
          }
          
          if (data.startsWith('[HISTORY_SUMMARY]')) {
            const summary = data.slice(17);
            if (onHistorySummary) {
              onHistorySummary(summary);
            }
            continue;
          }
          
          if (data.startsWith('[MODE]')) {
            const mode = data.slice(6) as ChatMode;
            if (onMode) {
              onMode(mode);
            }
            continue;
          }
          
          // Unescape newlines from SSE format
          const token = data.replace(/\\n/g, '\n');
          onToken(token);
        }
      }
    }
  } catch (error) {
    onError(error instanceof Error ? error.message : 'Unknown error');
  }
}

// Health check
export async function healthCheck(): Promise<{ status: string; milvus_connected: boolean }> {
  const response = await fetch(`${API_BASE}/health`);
  return response.json();
}

