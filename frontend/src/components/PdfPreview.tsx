import { useState, useEffect, useCallback, useRef } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import { X, ZoomIn, ZoomOut, ChevronLeft, ChevronRight, Loader2, FileText, Search, MapPin } from 'lucide-react';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import 'react-pdf/dist/Page/TextLayer.css';

// Configure PDF.js worker
pdfjs.GlobalWorkerOptions.workerSrc = `//unpkg.com/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.js`;

interface PdfPreviewProps {
  docId: string;
  filename: string;
  onClose: () => void;
  highlightText?: string;
  initialPage?: number;
}

// Normalize text for matching (remove extra spaces, newlines)
function normalizeText(text: string): string {
  return text
    .replace(/\s+/g, ' ')
    .replace(/[\r\n]+/g, ' ')
    .trim()
    .toLowerCase();
}

// Extract key phrases for matching (first N chars)
function extractKeyPhrases(text: string, maxLength: number = 50): string[] {
  const normalized = normalizeText(text);
  const phrases: string[] = [];
  
  // Take chunks from the beginning
  if (normalized.length > 0) {
    phrases.push(normalized.slice(0, Math.min(maxLength, normalized.length)));
  }
  
  // Also try middle and end for better matching
  if (normalized.length > maxLength * 2) {
    const mid = Math.floor(normalized.length / 2);
    phrases.push(normalized.slice(mid, mid + maxLength));
  }
  
  return phrases;
}

export default function PdfPreview({ 
  docId, 
  filename, 
  onClose, 
  highlightText,
  initialPage = 1 
}: PdfPreviewProps) {
  const [numPages, setNumPages] = useState<number>(0);
  const [pageNumber, setPageNumber] = useState<number>(initialPage);
  const [scale, setScale] = useState<number>(1.2);
  const [loading, setLoading] = useState<boolean>(true);
  const [searching, setSearching] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [foundPage, setFoundPage] = useState<number | null>(null);
  const [highlightApplied, setHighlightApplied] = useState<boolean>(false);
  const pdfDocRef = useRef<any>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const pdfUrl = `/api/documents/${docId}/file`;

  const onDocumentLoadSuccess = async (pdf: any) => {
    setNumPages(pdf.numPages);
    setLoading(false);
    pdfDocRef.current = pdf;
    
    // If we have highlight text, search for it
    if (highlightText && highlightText.length > 10) {
      setSearching(true);
      const foundPageNum = await searchTextInPdf(pdf, highlightText);
      setSearching(false);
      
      if (foundPageNum) {
        setFoundPage(foundPageNum);
        setPageNumber(foundPageNum);
      }
    }
  };

  const onDocumentLoadError = (error: Error) => {
    setError(`加载 PDF 失败: ${error.message}`);
    setLoading(false);
  };

  // Search for text across all pages
  const searchTextInPdf = async (pdf: any, searchText: string): Promise<number | null> => {
    const keyPhrases = extractKeyPhrases(searchText, 30);
    if (keyPhrases.length === 0) return null;
    
    for (let pageNum = 1; pageNum <= pdf.numPages; pageNum++) {
      try {
        const page = await pdf.getPage(pageNum);
        const textContent = await page.getTextContent();
        const pageText = textContent.items
          .map((item: any) => item.str)
          .join(' ');
        const normalizedPageText = normalizeText(pageText);
        
        // Check if any key phrase is found
        for (const phrase of keyPhrases) {
          if (normalizedPageText.includes(phrase)) {
            return pageNum;
          }
        }
      } catch (e) {
        console.warn(`Error reading page ${pageNum}:`, e);
      }
    }
    return null;
  };

  // Apply text highlighting after page renders
  const applyHighlighting = useCallback(() => {
    if (!highlightText || highlightApplied) return;
    
    // Wait for text layer to render
    setTimeout(() => {
      const textLayer = containerRef.current?.querySelector('.react-pdf__Page__textContent');
      if (!textLayer) return;
      
      const spans = textLayer.querySelectorAll('span');
      const keyPhrases = extractKeyPhrases(highlightText, 20);
      
      spans.forEach((span: Element) => {
        const spanText = normalizeText(span.textContent || '');
        
        for (const phrase of keyPhrases) {
          if (spanText.includes(phrase.slice(0, 15)) || phrase.includes(spanText.slice(0, 15))) {
            (span as HTMLElement).style.backgroundColor = 'rgba(250, 204, 21, 0.5)';
            (span as HTMLElement).style.borderRadius = '2px';
            
            // Scroll to first highlighted element
            if (!highlightApplied) {
              span.scrollIntoView({ behavior: 'smooth', block: 'center' });
              setHighlightApplied(true);
            }
            break;
          }
        }
      });
    }, 500);
  }, [highlightText, highlightApplied]);

  // Apply highlighting when page changes
  useEffect(() => {
    if (foundPage === pageNumber) {
      setHighlightApplied(false);
      applyHighlighting();
    }
  }, [pageNumber, foundPage, applyHighlighting]);

  const goToPrevPage = () => {
    setPageNumber(prev => Math.max(prev - 1, 1));
    setHighlightApplied(false);
  };

  const goToNextPage = () => {
    setPageNumber(prev => Math.min(prev + 1, numPages));
    setHighlightApplied(false);
  };

  const zoomIn = () => {
    setScale(prev => Math.min(prev + 0.2, 3));
  };

  const zoomOut = () => {
    setScale(prev => Math.max(prev - 0.2, 0.5));
  };

  const jumpToFound = () => {
    if (foundPage) {
      setPageNumber(foundPage);
      setHighlightApplied(false);
    }
  };

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.key === 'ArrowLeft') goToPrevPage();
      if (e.key === 'ArrowRight') goToNextPage();
      if (e.key === '+' || e.key === '=') zoomIn();
      if (e.key === '-') zoomOut();
      if (e.key === 'f' && foundPage) jumpToFound();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [numPages, onClose, foundPage]);

  // Custom text renderer for highlighting
  const customTextRenderer = useCallback(
    (textItem: { str: string }) => {
      if (!highlightText) return textItem.str;
      
      const keyPhrases = extractKeyPhrases(highlightText, 15);
      const normalizedStr = normalizeText(textItem.str);
      
      for (const phrase of keyPhrases) {
        if (normalizedStr.includes(phrase.slice(0, 10)) || phrase.includes(normalizedStr.slice(0, 10))) {
          return `<mark style="background-color: rgba(250, 204, 21, 0.6); padding: 2px; border-radius: 2px;">${textItem.str}</mark>`;
        }
      }
      
      return textItem.str;
    },
    [highlightText]
  );

  return (
    <div className="fixed inset-0 bg-black/80 z-50 flex flex-col">
      {/* Header */}
      <div className="bg-surface-900 text-white px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <FileText className="w-5 h-5" />
          <span className="font-medium">{filename}</span>
          <span className="text-surface-400 text-sm">
            第 {pageNumber} / {numPages} 页
          </span>
          {foundPage && (
            <span className="text-xs px-2 py-1 bg-yellow-500/20 text-yellow-300 rounded-full flex items-center gap-1">
              <MapPin className="w-3 h-3" />
              已定位到第 {foundPage} 页
            </span>
          )}
        </div>
        
        <div className="flex items-center gap-2">
          {/* Jump to found button */}
          {foundPage && pageNumber !== foundPage && (
            <button
              onClick={jumpToFound}
              className="px-3 py-1.5 bg-yellow-500/20 hover:bg-yellow-500/30 text-yellow-300 rounded-lg text-sm flex items-center gap-1 transition-colors"
              title="跳转到匹配位置 (F)"
            >
              <MapPin className="w-4 h-4" />
              跳转
            </button>
          )}
          
          {/* Zoom controls */}
          <button
            onClick={zoomOut}
            className="p-2 hover:bg-surface-700 rounded-lg transition-colors"
            title="缩小 (-)"
          >
            <ZoomOut className="w-5 h-5" />
          </button>
          <span className="text-sm w-16 text-center">{Math.round(scale * 100)}%</span>
          <button
            onClick={zoomIn}
            className="p-2 hover:bg-surface-700 rounded-lg transition-colors"
            title="放大 (+)"
          >
            <ZoomIn className="w-5 h-5" />
          </button>
          
          <div className="w-px h-6 bg-surface-600 mx-2" />
          
          {/* Page navigation */}
          <button
            onClick={goToPrevPage}
            disabled={pageNumber <= 1}
            className="p-2 hover:bg-surface-700 rounded-lg transition-colors disabled:opacity-50"
            title="上一页 (←)"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <input
            type="number"
            value={pageNumber}
            onChange={(e) => {
              const page = parseInt(e.target.value);
              if (page >= 1 && page <= numPages) {
                setPageNumber(page);
                setHighlightApplied(false);
              }
            }}
            className="w-16 px-2 py-1 bg-surface-700 rounded text-center text-sm"
            min={1}
            max={numPages}
          />
          <button
            onClick={goToNextPage}
            disabled={pageNumber >= numPages}
            className="p-2 hover:bg-surface-700 rounded-lg transition-colors disabled:opacity-50"
            title="下一页 (→)"
          >
            <ChevronRight className="w-5 h-5" />
          </button>
          
          <div className="w-px h-6 bg-surface-600 mx-2" />
          
          {/* Close button */}
          <button
            onClick={onClose}
            className="p-2 hover:bg-red-600 rounded-lg transition-colors"
            title="关闭 (Esc)"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>
      
      {/* Search status bar */}
      {highlightText && (
        <div className="bg-surface-800 text-white px-4 py-2 flex items-center gap-2">
          <Search className="w-4 h-4 text-surface-400" />
          {searching ? (
            <span className="text-sm text-surface-300 flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              正在搜索匹配文本...
            </span>
          ) : foundPage ? (
            <span className="text-sm text-green-400">
              ✓ 在第 {foundPage} 页找到匹配内容
            </span>
          ) : (
            <span className="text-sm text-surface-300">
              高亮文本: <span className="text-yellow-300">{highlightText.slice(0, 60)}...</span>
            </span>
          )}
        </div>
      )}
      
      {/* PDF Viewer */}
      <div ref={containerRef} className="flex-1 overflow-auto bg-surface-800 flex justify-center p-4">
        {loading && (
          <div className="flex items-center justify-center h-full">
            <Loader2 className="w-8 h-8 animate-spin text-primary-500" />
            <span className="ml-3 text-white">加载文档中...</span>
          </div>
        )}
        
        {error && (
          <div className="flex flex-col items-center justify-center h-full text-red-400">
            <FileText className="w-16 h-16 mb-4 opacity-50" />
            <p>{error}</p>
            <button
              onClick={onClose}
              className="mt-4 px-4 py-2 bg-surface-700 rounded-lg hover:bg-surface-600"
            >
              关闭
            </button>
          </div>
        )}
        
        <Document
          file={pdfUrl}
          onLoadSuccess={onDocumentLoadSuccess}
          onLoadError={onDocumentLoadError}
          loading={null}
          className="shadow-2xl"
        >
          <Page
            pageNumber={pageNumber}
            scale={scale}
            renderTextLayer={true}
            renderAnnotationLayer={true}
            className="bg-white"
            customTextRenderer={foundPage === pageNumber ? customTextRenderer : undefined}
            onRenderSuccess={() => {
              if (foundPage === pageNumber) {
                applyHighlighting();
              }
            }}
          />
        </Document>
      </div>
      
      {/* Footer with page thumbnails (optional for large PDFs) */}
      {numPages > 1 && numPages <= 20 && (
        <div className="bg-surface-900 px-4 py-2 flex justify-center gap-1 overflow-x-auto">
          {Array.from({ length: numPages }, (_, i) => i + 1).map(page => (
            <button
              key={page}
              onClick={() => {
                setPageNumber(page);
                setHighlightApplied(false);
              }}
              className={`w-8 h-8 rounded text-xs font-medium transition-colors relative ${
                page === pageNumber
                  ? 'bg-primary-500 text-white'
                  : page === foundPage
                  ? 'bg-yellow-500/30 text-yellow-300 ring-2 ring-yellow-500'
                  : 'bg-surface-700 text-surface-300 hover:bg-surface-600'
              }`}
            >
              {page}
              {page === foundPage && page !== pageNumber && (
                <span className="absolute -top-1 -right-1 w-2 h-2 bg-yellow-400 rounded-full" />
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
