import { CommonModule } from '@angular/common';
import { Component, OnInit } from '@angular/core';
import { FormsModule } from '@angular/forms';

interface DocumentSummary { doc_id: string; name: string; effective_date: string; chunk_count: number; }
interface Chunk { chunk_id: string; document_name: string; chapter: string; clause: string; page: number; effective_date: string; text: string; }
interface Turn { question: string; answer: string; }
interface ChatResult { request_id: string; answer: string; citations: Chunk[]; refused: boolean; mode: string; }
type FeedbackRating = 'up' | 'down';
interface FeedbackState { rating?: FeedbackRating; submitting?: boolean; error?: string; }

@Component({
  selector: 'rag-root', standalone: true, imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html', styleUrl: './app.component.css'
})
export class AppComponent implements OnInit {
  documents: DocumentSummary[] = [];
  selectedDocument = '';
  question = '';
  history: Turn[] = [];
  messages: Array<{ role: 'user' | 'assistant'; text: string; result?: ChatResult }> = [];
  feedbackStates: Record<string, FeedbackState> = {};
  source: Chunk | null = null;
  mode = '正在连接服务…';
  uploadStatus = '';
  busy = false;

  async ngOnInit(): Promise<void> {
    try {
      const [health, documents] = await Promise.all([this.get<{ status: string; mode: string }>('/health'), this.get<DocumentSummary[]>('/documents')]);
      this.mode = health.mode === 'demo' ? '演示模式 · BM25 检索与原文摘录' : '模型模式 · 混合检索、重排与引用校验';
      this.documents = documents;
    } catch (error: unknown) { this.mode = this.errorMessage(error); }
  }

  async upload(file: File | undefined): Promise<void> {
    if (!file) return;
    this.uploadStatus = '正在解析并入库…';
    const body = new FormData(); body.append('file', file);
    try {
      await this.post('/documents', body);
      this.documents = await this.get<DocumentSummary[]>('/documents');
      this.uploadStatus = `已入库：${file.name}`;
    } catch (error: unknown) { this.uploadStatus = this.errorMessage(error); }
  }

  async ask(): Promise<void> {
    const question = this.question.trim();
    if (!question || this.busy) return;
    this.busy = true; this.question = '';
    this.messages.push({ role: 'user', text: question });
    const assistant = { role: 'assistant' as const, text: '正在检索并校验引用…' };
    this.messages.push(assistant);
    try {
      const result = await this.streamChat(question);
      assistant.text = result.answer;
      this.history = result.refused ? this.history : [...this.history, { question, answer: result.answer.slice(0, 8000) }].slice(-3);
      this.messages[this.messages.length - 1] = { role: 'assistant', text: result.answer, result };
    } catch (error: unknown) { assistant.text = this.errorMessage(error); }
    finally { this.busy = false; }
  }

  showSource(chunk: Chunk): void { this.source = chunk; }

  async feedback(result: ChatResult, rating: FeedbackRating): Promise<void> {
    this.feedbackStates = {
      ...this.feedbackStates,
      [result.request_id]: { ...this.feedbackStates[result.request_id], submitting: true, error: undefined }
    };
    try {
      await this.post('/feedback', { request_id: result.request_id, rating });
      this.feedbackStates = {
        ...this.feedbackStates,
        [result.request_id]: { rating, submitting: false }
      };
    } catch (error: unknown) {
      this.feedbackStates = {
        ...this.feedbackStates,
        [result.request_id]: { ...this.feedbackStates[result.request_id], submitting: false, error: this.errorMessage(error) }
      };
    }
  }

  private async streamChat(question: string): Promise<ChatResult> {
    const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, history: this.history, doc_id: this.selectedDocument || null }) });
    if (!response.ok || !response.body) throw new Error(`请求失败（${response.status}）`);
    const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = '';
    while (true) {
      const chunk = await reader.read(); buffer += decoder.decode(chunk.value, { stream: !chunk.done });
      for (const frame of this.frames(buffer)) {
        buffer = buffer.slice(frame.end);
        if (frame.event === 'answer') return JSON.parse(frame.data) as ChatResult;
      }
      if (chunk.done) break;
    }
    throw new Error('连接中断，未收到完整答案');
  }

  private frames(buffer: string): Array<{ event: string; data: string; end: number }> {
    const frames: Array<{ event: string; data: string; end: number }> = []; let end = buffer.indexOf('\n\n');
    while (end >= 0) {
      const raw = buffer.slice(0, end); const event = raw.match(/^event: (.*)$/m)?.[1] ?? ''; const data = raw.split('\n').filter(line => line.startsWith('data: ')).map(line => line.slice(6)).join('\n');
      frames.push({ event, data, end: end + 2 }); buffer = buffer.slice(end + 2); end = buffer.indexOf('\n\n');
    }
    return frames;
  }

  private async get<T>(path: string): Promise<T> { const response = await fetch(`/api${path}`); if (!response.ok) throw new Error(`请求失败（${response.status}）`); return response.json() as Promise<T>; }
  private async post<T>(path: string, body: BodyInit | object): Promise<T> { const response = await fetch(`/api${path}`, { method: 'POST', headers: body instanceof FormData ? undefined : { 'Content-Type': 'application/json' }, body: body instanceof FormData ? body : JSON.stringify(body) }); if (!response.ok) throw new Error(`请求失败（${response.status}）`); return response.json() as Promise<T>; }
  private errorMessage(error: unknown): string { return error instanceof Error ? error.message : '请求失败'; }
}
