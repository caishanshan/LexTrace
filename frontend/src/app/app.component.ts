import { CommonModule } from '@angular/common';
import { Component, ElementRef, OnInit, ViewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';

interface DocumentSummary {
  doc_id: string;
  name: string;
  effective_date: string;
  chunk_count: number;
}

interface Chunk {
  chunk_id: string;
  doc_id?: string;
  document_name: string;
  chapter: string;
  clause: string;
  page: number;
  effective_date: string;
  text: string;
  parent_text?: string;
}

interface Turn {
  question: string;
  answer: string;
}

interface ChatResult {
  request_id: string;
  answer: string;
  citations: Chunk[];
  confidence?: number;
  refused: boolean;
  reason?: string;
  mode: string;
  usage?: { total_tokens?: number };
}

interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
  pending?: boolean;
  error?: boolean;
  result?: ChatResult;
}

type FeedbackRating = 'up' | 'down';
interface FeedbackState {
  rating?: FeedbackRating;
  submitting?: boolean;
  error?: string;
}

@Component({
  selector: 'rag-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  @ViewChild('messageScroll') private messageScroll?: ElementRef<HTMLDivElement>;

  documents: DocumentSummary[] = [];
  selectedDocument = '';
  docSearch = '';
  chapterFilter = '';
  effectiveDateFrom = '';
  uploadEffectiveDate = '';

  question = '';
  history: Turn[] = [];
  messages: ChatMessage[] = [];
  feedbackStates: Record<string, FeedbackState> = {};

  source: Chunk | null = null;
  sourceIndex = 0;
  sourceCopied = false;
  copiedRequestId = '';

  modeKind: 'loading' | 'demo' | 'real' | 'error' = 'loading';
  modeLabel = '连接中…';
  uploadStatus = '';
  uploadError = false;
  uploading = false;
  dragging = false;
  busy = false;
  stageText = '正在检索并校验引用…';

  readonly starterQuestions = [
    '差旅报销需要哪些材料？',
    '个人信息泄露后应当通知哪些对象？',
    '劳动合同试用期最长不得超过多久？',
    '数据出境安全评估一般需要几个工作日？',
  ];

  get totalChunks(): number {
    return this.documents.reduce((sum, doc) => sum + doc.chunk_count, 0);
  }

  get filteredDocuments(): DocumentSummary[] {
    const keyword = this.docSearch.trim().toLowerCase();
    if (!keyword) return this.documents;
    return this.documents.filter((doc) => doc.name.toLowerCase().includes(keyword));
  }

  get selectedDocSummary(): DocumentSummary | undefined {
    return this.documents.find((doc) => doc.doc_id === this.selectedDocument);
  }

  get hasActiveFilters(): boolean {
    return Boolean(this.selectedDocument || this.chapterFilter.trim() || this.effectiveDateFrom);
  }

  async ngOnInit(): Promise<void> {
    try {
      const [health, documents] = await Promise.all([
        this.get<{ status: string; mode: string }>('/health'),
        this.get<DocumentSummary[]>('/documents'),
      ]);
      if (health.mode === 'demo') {
        this.modeKind = 'demo';
        this.modeLabel = '演示模式 · BM25';
      } else {
        this.modeKind = 'real';
        this.modeLabel = '模型模式 · Hybrid + Rerank';
      }
      this.documents = documents;
    } catch (error: unknown) {
      this.modeKind = 'error';
      this.modeLabel = this.errorMessage(error);
    }
  }

  selectDocument(docId: string): void {
    this.selectedDocument = docId;
  }

  clearFilters(): void {
    this.selectedDocument = '';
    this.chapterFilter = '';
    this.effectiveDateFrom = '';
  }

  newConversation(): void {
    if (this.busy) return;
    this.messages = [];
    this.history = [];
    this.source = null;
    this.sourceIndex = 0;
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.dragging = true;
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.dragging = false;
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragging = false;
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      void this.upload(file);
    }
  }

  async upload(file: File | undefined, inputEl?: HTMLInputElement): Promise<void> {
    if (!file || this.uploading) return;
    this.uploading = true;
    this.uploadError = false;
    this.uploadStatus = `正在解析：${file.name}`;
    const body = new FormData();
    body.append('file', file);
    if (this.uploadEffectiveDate) {
      body.append('effective_date', this.uploadEffectiveDate);
    }
    try {
      const res = await this.post<{ doc_id: string; name: string; chunk_count: number }>('/documents', body);
      this.documents = await this.get<DocumentSummary[]>('/documents');
      this.uploadStatus = `已入库 ${res.name}（${res.chunk_count} 条片段）`;
      this.uploadEffectiveDate = '';
    } catch (error: unknown) {
      this.uploadError = true;
      this.uploadStatus = this.errorMessage(error);
    } finally {
      this.uploading = false;
      if (inputEl) inputEl.value = '';
    }
  }

  useStarter(prompt: string): void {
    this.question = prompt;
    void this.ask();
  }

  onComposerKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void this.ask();
    }
  }

  async ask(): Promise<void> {
    const question = this.question.trim();
    if (!question || this.busy) return;
    this.busy = true;
    this.stageText = '正在检索相关条款…';
    this.question = '';
    this.messages.push({ role: 'user', text: question });
    const assistant: ChatMessage = { role: 'assistant', text: '', pending: true };
    this.messages.push(assistant);
    this.scrollToBottom();

    try {
      const result = await this.streamChat(question);
      assistant.pending = false;
      assistant.text = result.answer;
      assistant.result = result;
      this.history = result.refused
        ? this.history
        : [...this.history, { question, answer: result.answer.slice(0, 8000) }].slice(-3);
      if (result.citations.length > 0 && !this.source) {
        this.showSource(result.citations[0], 1);
      }
    } catch (error: unknown) {
      assistant.pending = false;
      assistant.error = true;
      assistant.text = this.errorMessage(error);
    } finally {
      this.busy = false;
      this.scrollToBottom();
    }
  }

  showSource(chunk: Chunk, index: number): void {
    this.source = chunk;
    this.sourceIndex = index;
    this.sourceCopied = false;
  }

  closeSource(): void {
    this.source = null;
    this.sourceIndex = 0;
  }

  async copyText(text: string, requestId?: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      if (requestId) {
        this.copiedRequestId = requestId;
        setTimeout(() => {
          if (this.copiedRequestId === requestId) this.copiedRequestId = '';
        }, 1600);
      } else {
        this.sourceCopied = true;
        setTimeout(() => (this.sourceCopied = false), 1600);
      }
    } catch {
      // Clipboard API may be unavailable in insecure contexts.
    }
  }

  reasonLabel(reason?: string): string {
    switch (reason) {
      case 'low_retrieval_score':
        return '检索相关性过低';
      case 'insufficient_evidence':
        return '现有条款不足以支撑回答';
      case 'invalid_citations':
        return '引用校验未通过';
      case 'service_error':
        return '服务暂时异常';
      default:
        return '已触发拒答策略';
    }
  }

  formatScore(confidence?: number): string {
    if (confidence === undefined || confidence <= 0) return '';
    return `${Math.round(confidence * 100)}%`;
  }

  async feedback(result: ChatResult, rating: FeedbackRating): Promise<void> {
    this.feedbackStates = {
      ...this.feedbackStates,
      [result.request_id]: {
        ...this.feedbackStates[result.request_id],
        submitting: true,
        error: undefined,
      },
    };
    try {
      await this.post('/feedback', { request_id: result.request_id, rating });
      this.feedbackStates = {
        ...this.feedbackStates,
        [result.request_id]: { rating, submitting: false },
      };
    } catch (error: unknown) {
      this.feedbackStates = {
        ...this.feedbackStates,
        [result.request_id]: {
          ...this.feedbackStates[result.request_id],
          submitting: false,
          error: this.errorMessage(error),
        },
      };
    }
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      const el = this.messageScroll?.nativeElement;
      if (el) el.scrollTop = el.scrollHeight;
    }, 0);
  }

  private async streamChat(question: string): Promise<ChatResult> {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        history: this.history,
        doc_id: this.selectedDocument || null,
        chapter: this.chapterFilter.trim() || null,
        effective_date_from: this.effectiveDateFrom || null,
      }),
    });
    if (!response.ok || !response.body) {
      throw new Error(`请求失败（${response.status}）`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const chunk = await reader.read();
      buffer += decoder.decode(chunk.value, { stream: !chunk.done });
      for (const frame of this.frames(buffer)) {
        buffer = buffer.slice(frame.end);
        if (frame.event === 'status') {
          this.stageText = '正在生成并校验引用…';
        }
        if (frame.event === 'answer') {
          return JSON.parse(frame.data) as ChatResult;
        }
      }
      if (chunk.done) break;
    }
    throw new Error('连接中断，未收到完整答案');
  }

  private frames(buffer: string): Array<{ event: string; data: string; end: number }> {
    const frames: Array<{ event: string; data: string; end: number }> = [];
    let end = buffer.indexOf('\n\n');
    while (end >= 0) {
      const raw = buffer.slice(0, end);
      const event = raw.match(/^event: (.*)$/m)?.[1] ?? '';
      const data = raw
        .split('\n')
        .filter((line) => line.startsWith('data: '))
        .map((line) => line.slice(6))
        .join('\n');
      frames.push({ event, data, end: end + 2 });
      buffer = buffer.slice(end + 2);
      end = buffer.indexOf('\n\n');
    }
    return frames;
  }

  private async get<T>(path: string): Promise<T> {
    const response = await fetch(`/api${path}`);
    if (!response.ok) throw new Error(`请求失败（${response.status}）`);
    return response.json() as Promise<T>;
  }

  private async post<T>(path: string, body: BodyInit | object): Promise<T> {
    const response = await fetch(`/api${path}`, {
      method: 'POST',
      headers: body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
      body: body instanceof FormData ? body : JSON.stringify(body),
    });
    if (!response.ok) throw new Error(`请求失败（${response.status}）`);
    return response.json() as Promise<T>;
  }

  private errorMessage(error: unknown): string {
    return error instanceof Error ? error.message : '请求失败';
  }
}
