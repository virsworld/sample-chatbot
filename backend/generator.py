"""
Generator Service - OpenAI GPT for response generation
"""
from openai import OpenAI
from typing import List, Dict, Any, Generator
import config


class ResponseGenerator:
    """Service for generating responses using OpenAI GPT"""
    
    def __init__(self):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.GENERATION_MODEL
        
        # System prompt for general assistant
        self.system_prompt = """You are a helpful, knowledgeable assistant. Your role is to answer questions based on the provided context from the knowledge base.

Guidelines:
1. Answer questions accurately based on the provided context
2. If the context doesn't contain enough information to fully answer the question, say so clearly
3. Be concise but thorough in your responses
4. If you need to make assumptions or inferences beyond the context, clearly indicate this
5. Format your responses clearly with proper structure when appropriate
6. Be friendly and professional

Remember: You are a general-purpose assistant that can help with various topics based on the documents in the knowledge base."""

    def _format_context(self, documents: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into context string"""
        if not documents:
            return "No relevant documents found in the knowledge base."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.get("metadata", {}).get("source", "Unknown")
            text = doc.get("text", "")
            context_parts.append(f"[Document {i} - Source: {source}]\n{text}")
        
        return "\n\n".join(context_parts)
    
    def generate(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]] = None
    ) -> str:
        """
        Generate a response based on the query and retrieved documents
        
        Args:
            query: User's question
            documents: Retrieved relevant documents
            chat_history: Optional list of previous messages
            
        Returns:
            Generated response
        """
        # Format context from documents
        context = self._format_context(documents)
        
        # Build messages
        messages = [{"role": "system", "content": self.system_prompt}]
        
        # Add chat history if provided
        if chat_history:
            for msg in chat_history[-6:]:  # Keep last 6 messages for context
                messages.append(msg)
        
        # Add the current query with context
        user_message = f"""Context from knowledge base:
{context}

User Question: {query}

Please provide a helpful response based on the context above. If the context doesn't contain relevant information, let the user know."""
        
        messages.append({"role": "user", "content": user_message})
        
        # Generate response
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )
        
        return response.choices[0].message.content
    
    def generate_stream(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]] = None
    ) -> Generator[str, None, None]:
        """
        Generate a streaming response
        
        Yields:
            Response chunks as they're generated
        """
        # Format context from documents
        context = self._format_context(documents)
        
        # Build messages
        messages = [{"role": "system", "content": self.system_prompt}]
        
        if chat_history:
            for msg in chat_history[-6:]:
                messages.append(msg)
        
        user_message = f"""Context from knowledge base:
{context}

User Question: {query}

Please provide a helpful response based on the context above. If the context doesn't contain relevant information, let the user know."""
        
        messages.append({"role": "user", "content": user_message})
        
        # Generate streaming response
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# Singleton instance
generator = ResponseGenerator()
