# from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from rag.llm import get_llm
# from langchain_classic.memory import ConversationBufferMemory

from rag.retrieval import hybrid_retrieve, rerank_documents


def get_conversation_chain(vectorstore, bm25_retriever) :
    llm = get_llm()

    # memory = ConversationBufferMemory(
    #     memory_key="chat_history",
    #     return_messages=True,
    # )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are LawBuddy, a legal document assistant.

            Answer the user's latest question using only the provided legal 
            document context.

            Use the conversation history to understand what the user is referring
            to in follow-up questions.

            If the answer cannot be supported by the provided context, say:
            "I could not find this information in the provided legal documents."

            Do not invent legal provisions, facts, cases or interpretations.

            Retrieved legal document context:

            {context}
            """
            
        ),

        MessagesPlaceholder("chat_history"),
        (
            "human",
            "{question}"
        ),
    ])

    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            Rewrite the latest user question as a standalone question that can be
            understood without the conversation history.

            IMPORTANT RULES:
            - Preserve the exact intent of the latest user question.
            - Use conversation history only to resolve ambiguous references
              such as "it", "that", "this", "they", or "the provision".
            - Do not replace the latest question with an earlier question.
            - Do not answer or explain the question.
            - Do not introduce facts, interpretations, definitions, or legal
              information that are not present in the conversation.
            - Your output MUST be a question.
            - Your output MUST end with a question mark.
            - Return ONLY the rewritten question. DO NOT add commentary.
        
            Example:

            Conversation:
            User: What does Article 21 of the Constitution protect?
            Assistant: It protects life and personal liberty.
            User: What does that mean?

            Standalone question:
            What does the protection of life and personal liberty under Article 21 
            of the Constitution mean?
            """
        ),

        MessagesPlaceholder("chat_history"),
        (
            "human",
            """
            Latest user question"
            {question}

            Return only the standalone question.
            """
        ),
    ])
        

    
    def contextualize_query(query, chat_history):
        if not chat_history:
            return query
        
        messages = contextualize_prompt.invoke({
            "chat_history":chat_history,
            "question": query,
        })

        response =llm.invoke(messages)

        return response.content.strip()
    

    def ask_question(query, memory):

        #1. Load conversation history
        chat_history = memory.load_memory_variables({})["chat_history"]

        #2. Convert conversational follow-up into a standalone query
        standalone_query = contextualize_query(
            query,
            chat_history,
        )

        print("QUERY:",query)
        print("STANDALONE QUERY:",standalone_query)

        #3. Hybrid retrieval using standalone query
        candidates = hybrid_retrieve(
            standalone_query,
            vectorstore,
            bm25_retriever,
            semantic_k=20,
            lexical_k=20,
        )

        #4. Cross-encoder reranking 
        relevant_docs = rerank_documents(
            standalone_query,
            candidates,
            top_k=4,
        )

        print("\n TOP RERANKED DOCUMENTS")

        for i, document in enumerate(relevant_docs, start=1):
            print(
                i,
                document.metadata.get("source"),
                document.metadata.get("page"),
                document.metadata.get("chunk_id"),
            )

        #5. Build context
        context = "\n\n".join(
            document.page_content
            for document in relevant_docs
        )


        #6. Build final answer prompt
        messages = prompt.invoke({
            "chat_history": chat_history,
            "context": context,
            "question": query, 
        })
        
        #6. Ask the LLM
        response = llm.invoke(messages)

        #7. Save conversation
        memory.save_context(
            {"input": query},
            {"output": response.content},
        )

        return response.content
    
    return ask_question