"""Qwen LLM integration using DashScope SDK.

Supports both synchronous (SDK) and asynchronous (httpx) API calls.
"""

from typing import List, Generator, Optional, AsyncGenerator
import asyncio
import json
import dashscope
import httpx
from dashscope import Generation

from app.config import settings

# DashScope LLM API constants
DASHSCOPE_LLM_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

class QwenLLM:
    """
    Qwen LLM client using Alibaba Cloud DashScope.
    Supports both synchronous and streaming generation.
    """
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize LLM client.
        
        Args:
            api_key: DashScope API key
            model: LLM model name (qwen-turbo, qwen-plus, qwen-max)
        """
        self.api_key = api_key or settings.dashscope_api_key
        self.model = model or settings.llm_model
        
        dashscope.api_key = self.api_key
        
        # Default system prompt for RAG with citation
        self.system_prompt = """你是一个专业的问答助手。请根据给定的上下文信息回答用户的问题。

回答要求：
1. 只根据提供的上下文信息回答，不要编造信息
2. 如果上下文中没有相关信息，请明确说明
3. 回答要准确、简洁、有条理
4. **重要：在回答中使用 [1], [2], [3] 等标注引用来源**，标注放在相关陈述的句末
5. 每个引用标注对应上下文中的来源编号
6. 可以在一个句子中使用多个引用，如 [1][2]

示例回答格式：
"根据文档，封装包是指通过将电子文件及其元数据按指定结构打包而形成的数据单元[1]。封装过程需要遵循特定的技术规范[2][3]。"
"""
    
    def generate(
        self,
        question: str,
        context: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: List[dict] = None,
        history_summary: str = None,
    ) -> str:
        """
        Generate answer based on question and context.
        
        Args:
            question: User's question
            context: Retrieved context from vector search
            system_prompt: Custom system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Recent conversation history
            history_summary: Summary of older history
            
        Returns:
            Generated answer
        """
        prompt = self._build_prompt(question, context, history_summary)
        system = system_prompt or self.system_prompt
        
        messages = [{"role": "system", "content": system}]
        
        # Add recent history
        if history:
            messages.extend(history)
        
        # Add current question with context
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format='message'
            )
            
            if response.status_code == 200:
                return response.output.choices[0].message.content
            else:
                raise Exception(f"LLM API error: {response.code} - {response.message}")
                
        except Exception as e:
            raise Exception(f"Failed to generate answer: {str(e)}")
    
    def generate_stream(
        self,
        question: str,
        context: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: List[dict] = None,
        history_summary: str = None,
    ) -> Generator[str, None, None]:
        """
        Generate answer with streaming response.
        
        Args:
            question: User's question
            context: Retrieved context
            system_prompt: Custom system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            history: Recent conversation history
            history_summary: Summary of older history
            
        Yields:
            Token by token response
        """
        prompt = self._build_prompt(question, context, history_summary)
        system = system_prompt or self.system_prompt
        
        messages = [{"role": "system", "content": system}]
        
        # Add recent history
        if history:
            messages.extend(history)
        
        # Add current question with context
        messages.append({"role": "user", "content": prompt})
        
        try:
            responses = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format='message',
                stream=True,
                incremental_output=True
            )
            
            for response in responses:
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    if content:
                        yield content
                else:
                    raise Exception(f"LLM API error: {response.code} - {response.message}")
                    
        except Exception as e:
            yield f"\n\n[Error: {str(e)}]"
    
    def generate_direct(
        self,
        question: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: List[dict] = None,
    ) -> str:
        """
        Generate a direct answer without RAG context.
        
        Used for chitchat, general knowledge, and instruction-type queries
        that don't require document retrieval.
        
        Args:
            question: User's question
            system_prompt: Custom system prompt (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Conversation history (optional)
            
        Returns:
            Generated answer
        """
        default_system = """你是一个友好、知识渊博的AI助手。请直接回答用户的问题。

回答要求：
1. 回答要准确、简洁、有帮助
2. 对于问候语，友好回应
3. 对于常识问题，给出准确答案
4. 对于指令任务（如翻译、写作），认真完成
5. 如果不确定，诚实说明"""

        system = system_prompt or default_system
        
        messages = [{"role": "system", "content": system}]
        
        # Add conversation history if available
        if history:
            messages.extend(history)
        
        # Add current question
        messages.append({"role": "user", "content": question})
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format='message'
            )
            
            if response.status_code == 200:
                return response.output.choices[0].message.content
            else:
                raise Exception(f"LLM API error: {response.code} - {response.message}")
                
        except Exception as e:
            raise Exception(f"Failed to generate direct answer: {str(e)}")
    
    def generate_direct_stream(
        self,
        question: str,
        system_prompt: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: List[dict] = None,
    ) -> Generator[str, None, None]:
        """
        Generate a direct answer with streaming, without RAG context.
        
        Used for chitchat, general knowledge, and instruction-type queries
        that don't require document retrieval.
        
        Args:
            question: User's question
            system_prompt: Custom system prompt (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Conversation history (optional)
            
        Yields:
            Token by token response
        """
        default_system = """你是一个友好、知识渊博的AI助手。请直接回答用户的问题。

回答要求：
1. 回答要准确、简洁、有帮助
2. 对于问候语，友好回应
3. 对于常识问题，给出准确答案
4. 对于指令任务（如翻译、写作），认真完成
5. 如果不确定，诚实说明"""

        system = system_prompt or default_system
        
        messages = [{"role": "system", "content": system}]
        
        # Add conversation history if available
        if history:
            messages.extend(history)
        
        # Add current question
        messages.append({"role": "user", "content": question})
        
        try:
            responses = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format='message',
                stream=True,
                incremental_output=True
            )
            
            for response in responses:
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    if content:
                        yield content
                else:
                    raise Exception(f"LLM API error: {response.code} - {response.message}")
                    
        except Exception as e:
            yield f"\n\n[Error: {str(e)}]"
    
    def _build_prompt(
        self, 
        question: str, 
        context: str, 
        history_summary: str = None
    ) -> str:
        """Build the prompt with question, context, and optional history summary."""
        parts = []
        
        if history_summary:
            parts.append(f"## 之前对话的摘要\n{history_summary}\n")
        
        parts.append(f"## 上下文信息\n{context}\n")
        parts.append(f"## 用户问题\n{question}\n")
        parts.append("## 回答\n")
        
        return "请根据以下信息回答问题。\n\n" + "\n".join(parts)
    
    def summarize_history(
        self,
        history: List[dict],
        max_length: int = 200
    ) -> str:
        """
        Summarize conversation history into a brief summary.
        
        Args:
            history: List of messages with 'role' and 'content'
            max_length: Maximum length of summary
            
        Returns:
            Brief summary of the conversation
        """
        if not history:
            return ""
        
        # Build conversation text
        conversation = "\n".join([
            f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}"
            for m in history
        ])
        
        prompt = f"""请将以下对话摘要成一段简短的文字（不超过{max_length}字），保留关键信息：

{conversation}

摘要："""
        
        messages = [
            {"role": "system", "content": "你是一个专业的摘要助手，擅长提取对话的核心要点。"},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.3,  # Lower temperature for consistent summaries
                max_tokens=300,
                result_format='message'
            )
            
            if response.status_code == 200:
                return response.output.choices[0].message.content.strip()
            else:
                # Fallback: simple truncation
                return conversation[:max_length] + "..."
                
        except Exception:
            return conversation[:max_length] + "..."
    
    def rewrite_query(
        self,
        question: str,
        history: List[dict],
        history_summary: str = None
    ) -> str:
        """
        Rewrite user question to resolve references based on conversation history.
        
        This helps improve retrieval accuracy by expanding pronouns and references
        (e.g., "it", "this", "the document") into their actual referents.
        
        Args:
            question: Current user question (may contain references)
            history: Recent conversation history
            history_summary: Summary of older history
            
        Returns:
            Rewritten question with resolved references
        """
        if not history and not history_summary:
            # No history context, return original question
            return question
        
        # Build context from history
        context_parts = []
        if history_summary:
            context_parts.append(f"对话背景摘要：{history_summary}")
        
        if history:
            recent = "\n".join([
                f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:200]}"
                for m in history[-4:]  # Last 2 rounds
            ])
            context_parts.append(f"最近对话：\n{recent}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""根据对话历史，改写用户的当前问题，将其中的指代词（如"它"、"这个"、"上面提到的"等）替换为具体的内容。

{context}

当前问题：{question}

要求：
1. 如果问题中有指代词，将其替换为具体内容
2. 如果问题已经很清晰，保持原样
3. 只输出改写后的问题，不要解释
4. 保持问题简洁，不要过度扩展

改写后的问题："""

        messages = [
            {"role": "system", "content": "你是一个问题改写助手。你的任务是将用户问题中的指代词替换为具体内容，使问题更适合搜索。"},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.3,  # Low temperature for consistent rewrites
                max_tokens=200,
                result_format='message'
            )
            
            if response.status_code == 200:
                rewritten = response.output.choices[0].message.content.strip()
                # Remove quotes if present
                if rewritten.startswith('"') and rewritten.endswith('"'):
                    rewritten = rewritten[1:-1]
                if rewritten.startswith("'") and rewritten.endswith("'"):
                    rewritten = rewritten[1:-1]
                return rewritten
            else:
                # Fallback to original question
                return question
                
        except Exception:
            # Fallback to original question on error
            return question
    
    def decompose_query(
        self,
        question: str,
        max_queries: int = 3
    ) -> List[str]:
        """
        Decompose a complex question into multiple sub-queries for multi-hop retrieval.
        
        This helps improve recall for complex questions that require information
        from multiple sources or involve multiple aspects.
        
        Args:
            question: Complex user question
            max_queries: Maximum number of sub-queries to generate
            
        Returns:
            List of sub-queries (includes original if simple, or decomposed queries)
        """
        prompt = f"""分析以下问题，判断是否需要拆分为多个子查询来检索。

问题：{question}

规则：
1. 简单问题（只问一件事）：直接返回原问题，如 ["原问题"]
2. 复合问题（用"和"、"以及"、"并且"连接多个问题）：拆分为独立的子查询
3. 对比型问题（问"A与B的区别/不同/异同"）：必须拆分为分别查询A和B的子查询
4. 多跳问题（需要先知道A才能回答B）：拆分为按顺序的子查询
5. 最多拆分为{max_queries}个子查询
6. 用JSON数组格式返回

示例：
- "这个文档讲什么？" → ["这个文档讲什么？"]
- "文档引用了哪些标准，这些标准是什么时候发布的？" → ["文档引用了哪些标准？", "这些标准是什么时候发布的？"]
- "作者是谁，他们属于哪些机构？" → ["作者是谁？", "作者属于哪些机构？"]
- "电子会计凭证与会计账簿整理方面的区别?" → ["电子会计凭证的整理要求是什么？", "会计账簿的整理要求是什么？"]
- "TCP和UDP有什么不同？" → ["TCP协议的特点是什么？", "UDP协议的特点是什么？"]

返回JSON数组："""

        messages = [
            {"role": "system", "content": "你是一个问题分析助手。你的任务是将复杂问题拆分为更简单的子查询，以便更好地检索相关信息。只返回JSON数组，不要解释。"},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=300,
                result_format='message'
            )
            
            if response.status_code == 200:
                content = response.output.choices[0].message.content.strip()
                # Parse JSON array
                import json
                import re
                
                # Extract JSON array from response
                match = re.search(r'\[.*\]', content, re.DOTALL)
                if match:
                    queries = json.loads(match.group())
                    if isinstance(queries, list) and len(queries) > 0:
                        # Limit to max_queries
                        return queries[:max_queries]
                
                # Fallback: return original question
                return [question]
            else:
                return [question]
                
        except Exception:
            return [question]
    
    def compress_context(
        self,
        question: str,
        chunks: List[dict],
        max_sentences: int = 5
    ) -> List[dict]:
        """
        Extract only the most relevant sentences from each chunk.
        
        This reduces noise and token count by keeping only content
        that directly answers the question.
        
        Args:
            question: User's question
            chunks: List of chunks with 'content' and other fields
            max_sentences: Maximum sentences to keep per chunk
            
        Returns:
            List of chunks with compressed 'content'
        """
        if not chunks:
            return chunks
        
        compressed = []
        for chunk in chunks:
            content = chunk.get('content', '')
            if not content or len(content) < 100:
                # Short content, keep as-is
                compressed.append(chunk)
                continue
            
            prompt = f"""从以下文本中提取与问题最相关的{max_sentences}个句子。

问题：{question}

文本：
{content}

要求：
1. 只提取与问题直接相关的句子
2. 保持原句不变，不要改写
3. 按相关性排序，最相关的在前
4. 如果没有相关内容，返回"无相关内容"
5. 用换行分隔每个句子

相关句子："""

            messages = [
                {"role": "system", "content": "你是一个信息提取助手。只提取与问题相关的原文句子，不要解释或改写。"},
                {"role": "user", "content": prompt}
            ]
            
            try:
                response = Generation.call(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,  # Low temperature for consistent extraction
                    max_tokens=500,
                    result_format='message'
                )
                
                if response.status_code == 200:
                    extracted = response.output.choices[0].message.content.strip()
                    
                    if extracted and extracted != "无相关内容" and len(extracted) > 10:
                        # Create new chunk with compressed content
                        new_chunk = chunk.copy()
                        new_chunk['content'] = extracted
                        new_chunk['original_content'] = content  # Keep original for reference
                        compressed.append(new_chunk)
                    else:
                        # No relevant content, skip this chunk
                        continue
                else:
                    # API error, keep original
                    compressed.append(chunk)
                    
            except Exception:
                # Error, keep original
                compressed.append(chunk)
        
        return compressed
    
    def compress_context_batch(
        self,
        question: str,
        chunks: List[dict],
        max_sentences: int = 5
    ) -> List[dict]:
        """
        Batch compression: extract relevant sentences from ALL chunks in a single LLM call.
        
        This significantly reduces TTFT compared to one-by-one compression.
        
        Args:
            question: User's question
            chunks: List of chunks with 'content' and other fields
            max_sentences: Maximum sentences to keep per chunk
            
        Returns:
            List of chunks with compressed 'content'
        """
        import json
        import re
        import logging
        
        logger = logging.getLogger(__name__)
        
        if not chunks:
            return chunks
        
        # Separate short chunks (keep as-is) from chunks needing compression
        short_chunks = []
        to_compress = []
        to_compress_indices = []  # Track original indices for mapping back
        
        for i, chunk in enumerate(chunks):
            content = chunk.get('content', '')
            if not content or len(content) < 100:
                short_chunks.append((i, chunk))
            else:
                to_compress.append(chunk)
                to_compress_indices.append(i)
        
        # If nothing to compress, return original
        if not to_compress:
            return chunks
        
        # Build batch prompt with numbered chunks
        chunks_text_parts = []
        for idx, chunk in enumerate(to_compress, start=1):
            content = chunk.get('content', '')
            # Truncate very long content to avoid token limits
            if len(content) > 2000:
                content = content[:2000] + "..."
            chunks_text_parts.append(f"[Chunk {idx}]\n{content}")
        
        chunks_text = "\n\n".join(chunks_text_parts)
        
        prompt = f"""从以下多个文本块中，分别提取与问题最相关的句子（每块最多{max_sentences}句）。

问题：{question}

{chunks_text}

请用严格的JSON格式返回结果，格式如下：
{{
  "results": [
    {{"id": 1, "relevant": true, "sentences": ["句子1", "句子2"]}},
    {{"id": 2, "relevant": false}},
    {{"id": 3, "relevant": true, "sentences": ["句子1"]}}
  ]
}}

规则：
1. id 对应 Chunk 编号（从1开始）
2. relevant=true 表示该块有相关内容，sentences 包含提取的原文句子
3. relevant=false 表示该块无相关内容，无需 sentences 字段
4. 保持原句不变，不要改写
5. 必须返回所有 Chunk 的结果
6. 只输出 JSON，不要解释

JSON结果："""

        messages = [
            {"role": "system", "content": "你是一个信息提取助手。从多个文本块中提取与问题相关的原文句子，以JSON格式返回。"},
            {"role": "user", "content": prompt}
        ]
        
        try:
            logger.info(f"[Compression] Batch mode: compressing {len(to_compress)} chunks in single LLM call")
            
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_tokens=2000,
                result_format='message'
            )
            
            if response.status_code != 200:
                logger.warning(f"[Compression] Batch LLM call failed: {response.code}, falling back to one-by-one")
                return self.compress_context(question, chunks, max_sentences)
            
            raw_content = response.output.choices[0].message.content.strip()
            
            # Parse JSON from response
            json_match = re.search(r'\{[\s\S]*\}', raw_content)
            if not json_match:
                logger.warning("[Compression] Batch mode: no JSON found in response, falling back to one-by-one")
                return self.compress_context(question, chunks, max_sentences)
            
            parsed = json.loads(json_match.group())
            results_list = parsed.get("results", [])
            
            if not results_list:
                logger.warning("[Compression] Batch mode: empty results, falling back to one-by-one")
                return self.compress_context(question, chunks, max_sentences)
            
            # Build a mapping from chunk id (1-based) to result
            results_map = {}
            for item in results_list:
                chunk_id = item.get("id")
                if chunk_id is not None:
                    results_map[chunk_id] = item
            
            # Reconstruct chunks list
            compressed_map = {}  # original_index -> compressed_chunk
            
            for idx, chunk in enumerate(to_compress, start=1):
                original_idx = to_compress_indices[idx - 1]
                result = results_map.get(idx)
                
                if result is None:
                    # No result for this chunk, keep original
                    compressed_map[original_idx] = chunk
                elif not result.get("relevant", True):
                    # Marked as not relevant, skip this chunk
                    continue
                else:
                    sentences = result.get("sentences", [])
                    if sentences and isinstance(sentences, list):
                        new_chunk = chunk.copy()
                        new_chunk['original_content'] = chunk.get('content', '')
                        new_chunk['content'] = "\n".join(sentences[:max_sentences])
                        compressed_map[original_idx] = new_chunk
                    else:
                        # No sentences extracted, skip this chunk
                        continue
            
            # Add back short chunks
            for orig_idx, chunk in short_chunks:
                compressed_map[orig_idx] = chunk
            
            # Sort by original index to maintain order
            final_chunks = [compressed_map[i] for i in sorted(compressed_map.keys())]
            
            logger.info(f"[Compression] Batch mode: {len(chunks)} -> {len(final_chunks)} chunks after compression")
            
            return final_chunks
            
        except json.JSONDecodeError as e:
            logger.warning(f"[Compression] Batch mode: JSON parse error ({e}), falling back to one-by-one")
            return self.compress_context(question, chunks, max_sentences)
        except Exception as e:
            logger.warning(f"[Compression] Batch mode: unexpected error ({e}), falling back to one-by-one")
            return self.compress_context(question, chunks, max_sentences)
    
    def chat(
        self,
        messages: List[dict],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        """
        Multi-turn chat interface.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Assistant's response
        """
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format='message'
            )
            
            if response.status_code == 200:
                return response.output.choices[0].message.content
            else:
                raise Exception(f"LLM API error: {response.code} - {response.message}")
                
        except Exception as e:
            raise Exception(f"Failed to generate response: {str(e)}")
    
    # =========================================================================
    # Async Methods (for use in FastAPI async handlers)
    # =========================================================================
    
    async def generate_async(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: Optional[List[dict]] = None,
        history_summary: Optional[str] = None,
    ) -> str:
        """
        Generate answer based on question and context (async).
        
        Uses httpx for true async HTTP calls.
        
        Args:
            question: User's question
            context: Retrieved context from vector search
            system_prompt: Custom system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Recent conversation history
            history_summary: Summary of older history
            
        Returns:
            Generated answer
        """
        prompt = self._build_prompt(question, context, history_summary)
        system = system_prompt or self.system_prompt
        
        messages = [{"role": "system", "content": system}]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": prompt})
        
        return await self._call_llm_async(messages, temperature, max_tokens)
    
    async def generate_direct_async(
        self,
        question: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: Optional[List[dict]] = None,
    ) -> str:
        """
        Generate a direct answer without RAG context (async).
        
        Args:
            question: User's question
            system_prompt: Custom system prompt (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Conversation history (optional)
            
        Returns:
            Generated answer
        """
        default_system = """你是一个友好、知识渊博的AI助手。请直接回答用户的问题。

回答要求：
1. 回答要准确、简洁、有帮助
2. 对于问候语，友好回应
3. 对于常识问题，给出准确答案
4. 对于指令任务（如翻译、写作），认真完成
5. 如果不确定，诚实说明"""

        system = system_prompt or default_system
        
        messages = [{"role": "system", "content": system}]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": question})
        
        return await self._call_llm_async(messages, temperature, max_tokens)
    
    async def _call_llm_async(
        self,
        messages: List[dict],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """
        Make async LLM API call using httpx.
        
        Args:
            messages: List of message dicts
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Generated content
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "messages": messages
            },
            "parameters": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "result_format": "message"
            }
        }
        
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    DASHSCOPE_LLM_URL,
                    headers=headers,
                    json=payload
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return data["output"]["choices"][0]["message"]["content"]
                else:
                    raise Exception(f"LLM API error: {response.status_code} - {response.text}")
        except Exception as e:
            raise Exception(f"Failed to generate answer: {str(e)}")
    
    async def generate_stream_async(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: Optional[List[dict]] = None,
        history_summary: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate answer with streaming response (async).
        
        Uses httpx with SSE streaming for true async.
        
        Args:
            question: User's question
            context: Retrieved context
            system_prompt: Custom system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            history: Recent conversation history
            history_summary: Summary of older history
            
        Yields:
            Token by token response
        """
        prompt = self._build_prompt(question, context, history_summary)
        system = system_prompt or self.system_prompt
        
        messages = [{"role": "system", "content": system}]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": prompt})
        
        async for token in self._stream_llm_async(messages, temperature, max_tokens):
            yield token
    
    async def generate_direct_stream_async(
        self,
        question: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        history: Optional[List[dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a direct answer with streaming (async).
        
        Args:
            question: User's question
            system_prompt: Custom system prompt (optional)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            history: Conversation history (optional)
            
        Yields:
            Token by token response
        """
        default_system = """你是一个友好、知识渊博的AI助手。请直接回答用户的问题。

回答要求：
1. 回答要准确、简洁、有帮助
2. 对于问候语，友好回应
3. 对于常识问题，给出准确答案
4. 对于指令任务（如翻译、写作），认真完成
5. 如果不确定，诚实说明"""

        system = system_prompt or default_system
        
        messages = [{"role": "system", "content": system}]
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": question})
        
        async for token in self._stream_llm_async(messages, temperature, max_tokens):
            yield token
    
    async def _stream_llm_async(
        self,
        messages: List[dict],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> AsyncGenerator[str, None]:
        """
        Stream LLM response using httpx SSE.
        
        Args:
            messages: List of message dicts
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Yields:
            Token by token response
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-SSE": "enable"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "messages": messages
            },
            "parameters": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "result_format": "message",
                "incremental_output": True
            }
        }
        
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    DASHSCOPE_LLM_URL,
                    headers=headers,
                    json=payload
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            data_str = line[5:].strip()
                            if data_str:
                                try:
                                    data = json.loads(data_str)
                                    content = data.get("output", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
                                    if content:
                                        yield content
                                except json.JSONDecodeError:
                                    continue
        except Exception as e:
            yield f"\n\n[Error: {str(e)}]"
    
    async def summarize_history_async(
        self,
        history: List[dict],
        max_length: int = 200
    ) -> str:
        """
        Summarize conversation history (async).
        
        Uses asyncio.to_thread for less critical sync operations.
        
        Args:
            history: List of messages with 'role' and 'content'
            max_length: Maximum length of summary
            
        Returns:
            Brief summary of the conversation
        """
        # Use to_thread for lower-priority operations
        return await asyncio.to_thread(self.summarize_history, history, max_length)
    
    async def rewrite_query_async(
        self,
        question: str,
        history: List[dict],
        history_summary: Optional[str] = None
    ) -> str:
        """
        Rewrite user question to resolve references (async).
        
        Uses asyncio.to_thread for lower-priority operations.
        
        Args:
            question: Current user question
            history: Recent conversation history
            history_summary: Summary of older history
            
        Returns:
            Rewritten question with resolved references
        """
        return await asyncio.to_thread(self.rewrite_query, question, history, history_summary)
    
    async def decompose_query_async(
        self,
        question: str,
        max_queries: int = 3
    ) -> List[str]:
        """
        Decompose a complex question into sub-queries (async).
        
        Uses asyncio.to_thread for lower-priority operations.
        
        Args:
            question: Complex user question
            max_queries: Maximum number of sub-queries
            
        Returns:
            List of sub-queries
        """
        return await asyncio.to_thread(self.decompose_query, question, max_queries)

