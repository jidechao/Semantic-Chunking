"""Intent classification module for RAG query routing.

This module provides intent classification to determine whether a user query
should be handled by RAG (document-based QA) or direct LLM response.
"""

import re
import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List

import dashscope
from dashscope import Generation

from app.config import settings

logger = logging.getLogger(__name__)


class IntentType(Enum):
    """Types of user intents."""
    CHITCHAT = "chitchat"              # 闲聊/问候
    GENERAL_KNOWLEDGE = "general_knowledge"  # 通用知识问答
    INSTRUCTION = "instruction"         # 指令类任务
    DOCUMENT_QA = "document_qa"         # 文档问答 (需要RAG)
    UNCERTAIN = "uncertain"             # 不确定 (保守策略走RAG)


@dataclass
class IntentResult:
    """Result of intent classification."""
    intent: IntentType
    confidence: float  # 0.0 - 1.0
    reason: str
    method: str  # "rule" or "llm"
    
    @property
    def requires_rag(self) -> bool:
        """Whether this intent requires RAG processing."""
        return self.intent in (IntentType.DOCUMENT_QA, IntentType.UNCERTAIN)


# ============================================================================
# Rule-based Pattern Definitions
# ============================================================================

# 闲聊/问候类 - 高置信度匹配
CHITCHAT_PATTERNS = [
    # 问候语
    r"^(你好|您好|hi|hello|hey|嗨|哈喽|喂)[\s!！。？\?]*$",
    r"^(早上好|下午好|晚上好|早安|晚安)[\s!！。？\?]*$",
    # 感谢
    r"^(谢谢|感谢|thanks|thank you|thx|多谢|非常感谢).*$",
    # 告别
    r"^(再见|拜拜|bye|goodbye|回见|下次见|886|88)[\s!！。？\?]*$",
    # 确认/应答
    r"^(好的|好|ok|okay|嗯|嗯嗯|明白|了解|知道了|收到)[\s!！。？\?]*$",
    # 情感表达
    r"^(哈哈|呵呵|嘿嘿|哦|噢|啊|呀|吼吼)[\s!！。？]*$",
    # 自我介绍请求
    r"^(你是谁|你叫什么|介绍一下你自己|你是什么)[\s?？]*$",
    # 能力询问
    r"^(你能做什么|你会什么|你有什么功能)[\s?？]*$",
]

# 通用知识类 - 不涉及特定文档的常识问题
GENERAL_KNOWLEDGE_PATTERNS = [
    # 百科类问题
    r"(首都|省会|人口|面积)(是|在|有)(哪|什么|多少)",
    r"(的首都|的省会|的人口|的面积|在哪里|在哪个|位于哪)",
    r"(是什么意思|怎么读|怎么写|英文是什么)",
    r"(是谁发明的|是谁创造的|是谁写的|谁创立的)",
    r"(哪一年|什么时候|多少年|几月几号)",
    # 常识问答
    r"^(什么是|谁是|哪个是|为什么会)",
    r"(怎么做|如何做|怎样做|怎么弄)(?!.*文档|.*文件|.*资料|.*知识库)",
    # 数学/计算
    r"^[\d\s\+\-\*\/\(\)\.]+[=等于]",
    r"(加|减|乘|除|等于多少|计算)",
    # 时间日期
    r"(今天|明天|昨天|这周|下周|今年|去年|现在)(是|几号|星期几|什么日子)",
]

# 指令类 - 需要LLM执行特定任务
INSTRUCTION_PATTERNS = [
    # 翻译
    r"(翻译|translate|翻成|译成|用.*说)",
    # 写作/创作
    r"(写一|帮我写|写个|写篇|创作|编写|起草)",
    r"(写诗|写歌|写故事|写文章|写邮件|写信)",
    # 总结/概括 (无文档上下文时)
    r"^(总结一下|概括一下|归纳一下|简述一下)$",
    # 解释/说明
    r"^(解释一下|说明一下|讲解一下)",
    # 格式转换
    r"(转换成|改写成|换成|变成)",
    # 代码相关
    r"(写.*代码|编程|写.*程序|实现.*功能)",
    r"(debug|调试|修复.*bug|优化.*代码)",
    # 对比/分析 (通用)
    r"^(比较一下|对比一下|分析一下)(?!.*文档|.*文件)",
]

# 文档相关特征 - 强烈暗示需要RAG
DOCUMENT_PATTERNS = [
    # 明确提及文档/文件/知识库
    r"(文档|文件|资料|报告|论文|手册|说明书|规范|标准)",
    r"(知识库|数据库|语料库|文献库|资料库)",
    r"(pdf|word|excel|ppt|文本|附件)",
    # 明确要求查阅/检索
    r"(查看|查阅|检索|搜索|查找|查询)(你的|我的|系统|资料|知识|一下|下)",
    # 引用类语句
    r"(根据|按照|参考|引用|依据|基于)(上述|以上|前面|之前|刚才|文档|资料|知识)",
    r"(上面|前面|之前|刚才)(说的|提到的|描述的|讲的)",
    # 上下文引用
    r"(这个|那个|这篇|那篇)(文档|文章|内容|资料)",
    r"(你刚才|刚才你|前面你|上面你)",
    # 专业术语搜索
    r"(定义是什么|概念是什么|含义是什么)$",
]


class IntentClassifier:
    """
    Hybrid intent classifier using rules and LLM fallback.
    
    Classification strategy:
    1. Rule-based quick matching for high-confidence cases
    2. LLM fallback for uncertain cases (if enabled)
    3. Default to RAG (conservative) when still uncertain
    """
    
    def __init__(self):
        """Initialize the classifier."""
        self.api_key = settings.dashscope_api_key
        self.model = settings.llm_model
        dashscope.api_key = self.api_key
        
        # Compile regex patterns for efficiency
        self._chitchat_patterns = [re.compile(p, re.IGNORECASE) for p in CHITCHAT_PATTERNS]
        self._general_patterns = [re.compile(p, re.IGNORECASE) for p in GENERAL_KNOWLEDGE_PATTERNS]
        self._instruction_patterns = [re.compile(p, re.IGNORECASE) for p in INSTRUCTION_PATTERNS]
        self._document_patterns = [re.compile(p, re.IGNORECASE) for p in DOCUMENT_PATTERNS]
    
    def classify(
        self,
        question: str,
        history: Optional[List[dict]] = None,
        doc_ids: Optional[List[str]] = None
    ) -> IntentResult:
        """
        Classify user intent using hybrid strategy.
        
        Args:
            question: User's question
            history: Conversation history (if any)
            doc_ids: Document IDs in scope (if any)
            
        Returns:
            IntentResult with classification details
        """
        # If doc_ids are specified, user explicitly wants document-based QA
        if doc_ids and len(doc_ids) > 0:
            logger.debug(f"[IntentClassify] doc_ids specified, forcing DOCUMENT_QA")
            return IntentResult(
                intent=IntentType.DOCUMENT_QA,
                confidence=1.0,
                reason="用户指定了文档范围",
                method="rule"
            )
        
        # Step 1: Rule-based classification
        rule_result = self._rule_based_classify(question)
        
        if rule_result.confidence >= 0.8:
            logger.info(f"[IntentClassify] Rule matched: {rule_result.intent.value} "
                       f"(confidence={rule_result.confidence:.2f}, reason={rule_result.reason})")
            return rule_result
        
        # Step 2: LLM fallback (if enabled and rules are uncertain)
        if settings.chat_intent_llm_fallback:
            logger.debug(f"[IntentClassify] Rule uncertain (confidence={rule_result.confidence:.2f}), "
                        f"trying LLM classification")
            llm_result = self._llm_classify(question, history)
            
            if llm_result.confidence >= 0.7:
                logger.info(f"[IntentClassify] LLM classified: {llm_result.intent.value} "
                           f"(confidence={llm_result.confidence:.2f})")
                return llm_result
        
        # Step 3: Default to UNCERTAIN (conservative, will use RAG)
        logger.info(f"[IntentClassify] Uncertain, defaulting to RAG")
        return IntentResult(
            intent=IntentType.UNCERTAIN,
            confidence=0.5,
            reason="无法明确判断意图，保守策略使用RAG",
            method="fallback"
        )
    
    def _rule_based_classify(self, question: str) -> IntentResult:
        """
        Rule-based intent classification using regex patterns.
        
        Args:
            question: User's question
            
        Returns:
            IntentResult from rule matching
        """
        question = question.strip()
        
        # Check for document-related patterns first (highest priority for RAG)
        for pattern in self._document_patterns:
            if pattern.search(question):
                return IntentResult(
                    intent=IntentType.DOCUMENT_QA,
                    confidence=0.9,
                    reason=f"匹配文档相关模式: {pattern.pattern[:30]}...",
                    method="rule"
                )
        
        # Check chitchat patterns (high confidence for short greetings)
        for pattern in self._chitchat_patterns:
            if pattern.search(question):
                return IntentResult(
                    intent=IntentType.CHITCHAT,
                    confidence=0.95,
                    reason=f"匹配闲聊模式",
                    method="rule"
                )
        
        # Check instruction patterns
        for pattern in self._instruction_patterns:
            if pattern.search(question):
                return IntentResult(
                    intent=IntentType.INSTRUCTION,
                    confidence=0.85,
                    reason=f"匹配指令模式",
                    method="rule"
                )
        
        # Check general knowledge patterns
        for pattern in self._general_patterns:
            if pattern.search(question):
                # Lower confidence if question is long (might be document-specific)
                confidence = 0.8 if len(question) < 50 else 0.6
                return IntentResult(
                    intent=IntentType.GENERAL_KNOWLEDGE,
                    confidence=confidence,
                    reason=f"匹配通用知识模式",
                    method="rule"
                )
        
        # No clear match - uncertain
        return IntentResult(
            intent=IntentType.UNCERTAIN,
            confidence=0.3,
            reason="无明确规则匹配",
            method="rule"
        )
    
    def _llm_classify(
        self,
        question: str,
        history: Optional[List[dict]] = None
    ) -> IntentResult:
        """
        Use LLM to classify intent when rules are uncertain.
        
        Args:
            question: User's question
            history: Conversation history
            
        Returns:
            IntentResult from LLM classification
        """
        # Build context from history if available
        context_info = ""
        if history and len(history) > 0:
            recent = history[-4:]  # Last 2 rounds
            context_info = "\n最近对话：\n" + "\n".join([
                f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:100]}"
                for m in recent
            ])
        
        prompt = f"""请判断以下用户问题的意图类型。

用户问题：{question}
{context_info}

意图类型说明：
1. chitchat - 闲聊问候（如：你好、谢谢、再见、你是谁）
2. general_knowledge - 通用知识问答（如：首都是哪里、怎么做某事、常识问题）
3. instruction - 指令任务（如：翻译、写代码、写文章、总结）
4. document_qa - 需要查阅特定文档才能回答的问题（如：专业术语定义、特定报告内容）

请只输出一个JSON，格式为：
{{"intent": "类型", "confidence": 0.0-1.0, "reason": "判断理由"}}

注意：
- 如果问题涉及特定领域知识或需要查阅资料，选择 document_qa
- 如果是简单问候或闲聊，选择 chitchat
- 如果是请求执行某个任务（翻译、写作等），选择 instruction
- 如果是常识性问题，选择 general_knowledge
- confidence 表示你对判断的确信程度"""

        messages = [
            {"role": "system", "content": "你是一个意图分类助手，请准确判断用户问题的意图类型。只输出JSON，不要其他内容。"},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = Generation.call(
                model=self.model,
                messages=messages,
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=150,
                result_format='message'
            )
            
            if response.status_code == 200:
                content = response.output.choices[0].message.content.strip()
                return self._parse_llm_response(content)
            else:
                logger.warning(f"[IntentClassify] LLM API error: {response.code}")
                return IntentResult(
                    intent=IntentType.UNCERTAIN,
                    confidence=0.4,
                    reason="LLM API调用失败",
                    method="llm"
                )
                
        except Exception as e:
            logger.warning(f"[IntentClassify] LLM classification failed: {e}")
            return IntentResult(
                intent=IntentType.UNCERTAIN,
                confidence=0.4,
                reason=f"LLM分类异常: {str(e)[:50]}",
                method="llm"
            )
    
    def _parse_llm_response(self, content: str) -> IntentResult:
        """
        Parse LLM response JSON into IntentResult.
        
        Args:
            content: LLM response content
            
        Returns:
            Parsed IntentResult
        """
        import json
        
        try:
            # Try to extract JSON from response
            content = content.strip()
            if content.startswith("```"):
                # Remove markdown code blocks
                content = re.sub(r"```(?:json)?\s*", "", content)
                content = content.replace("```", "").strip()
            
            data = json.loads(content)
            
            intent_str = data.get("intent", "uncertain").lower()
            confidence = float(data.get("confidence", 0.5))
            reason = data.get("reason", "LLM判断")
            
            # Map string to enum
            intent_map = {
                "chitchat": IntentType.CHITCHAT,
                "general_knowledge": IntentType.GENERAL_KNOWLEDGE,
                "instruction": IntentType.INSTRUCTION,
                "document_qa": IntentType.DOCUMENT_QA,
                "uncertain": IntentType.UNCERTAIN,
            }
            
            intent = intent_map.get(intent_str, IntentType.UNCERTAIN)
            
            return IntentResult(
                intent=intent,
                confidence=confidence,
                reason=reason,
                method="llm"
            )
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"[IntentClassify] Failed to parse LLM response: {e}")
            return IntentResult(
                intent=IntentType.UNCERTAIN,
                confidence=0.4,
                reason=f"LLM响应解析失败",
                method="llm"
            )

