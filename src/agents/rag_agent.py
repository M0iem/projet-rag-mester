from typing import TypedDict, Annotated, Sequence, Dict, Any, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
import operator
from src.config import Config
from src.tools.search_tools import SearchTools

# Define State
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    search_results: str
    answer: str
    iteration: int
    max_iterations: int

class RAGAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model=Config.GROQ_MODEL,
            temperature=Config.TEMPERATURE,
            api_key=Config.GROQ_API_KEY
        )
        self.search_tools = SearchTools()
        self.memory = MemorySaver()
        self.agent = self._build_graph()
        
    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("analyze_query", self._analyze_query)
        workflow.add_node("search_documents", self._search_documents)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("evaluate_answer", self._evaluate_answer)
        
        workflow.set_entry_point("analyze_query")
        workflow.add_edge("analyze_query", "search_documents")
        workflow.add_edge("search_documents", "generate_answer")
        workflow.add_edge("generate_answer", "evaluate_answer")
        
        workflow.add_conditional_edges(
            "evaluate_answer",
            self._should_continue,
            {
                "continue": "search_documents",
                "end": END
            }
        )
        
        return workflow.compile(checkpointer=self.memory)
    
    def _analyze_query(self, state: AgentState) -> Dict:
        query = state.get("query", "")
        
        analysis_prompt = f"""
        Analyze this tourism query and identify:
        1. The main topic (e.g., city, attraction, general information)
        2. Key entities mentioned
        3. Type of information needed (facts, recommendations, general info)
        
        Query: {query}
        
        Provide a structured analysis.
        """
        
        response = self.llm.invoke([HumanMessage(content=analysis_prompt)])
        
        return {
            "query": query,
            "messages": state.get("messages", []) + [response],
            "iteration": state.get("iteration", 0) + 1,
            "max_iterations": state.get("max_iterations", 3)
        }
    
    def _search_documents(self, state: AgentState) -> Dict:
        query = state.get("query", "")
        # Utiliser la méthode directe de recherche au lieu de l'outil
        search_result = self.search_tools._search_documents_impl(query)
        
        return {
            "search_results": search_result,
            "messages": state.get("messages", []) + [AIMessage(content=f"Found relevant information for: {query}")]
        }
    
    def _generate_answer(self, state: AgentState) -> Dict:
        query = state.get("query", "")
        search_results = state.get("search_results", "")
        
        if not search_results or search_results == "No relevant documents found.":
            prompt = f"Answer this tourism question based on your general knowledge: {query}"
        else:
            prompt = f"""
            Based on the following information, answer the tourism question.
            
            Information:
            {search_results}
            
            Question: {query}
            
            Provide a comprehensive, helpful answer.
            """
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        answer = response.content
        
        return {
            "answer": answer,
            "messages": state.get("messages", []) + [response]
        }
    
    def _evaluate_answer(self, state: AgentState) -> Dict:
        query = state.get("query", "")
        answer = state.get("answer", "")
        iteration = state.get("iteration", 1)
        max_iterations = state.get("max_iterations", 3)
        
        evaluation_prompt = f"""
        Evaluate if this answer fully addresses the question.
        
        Question: {query}
        Answer: {answer}
        
        Rate the answer on a scale of 1-10 (10 being perfect).
        Also, identify if any key information is missing.
        
        Format:
        Score: [score]
        Missing information: [list or "None"]
        """
        
        response = self.llm.invoke([HumanMessage(content=evaluation_prompt)])
        
        evaluation = response.content
        score = 5
        try:
            for line in evaluation.split("\n"):
                if "Score:" in line:
                    score = int("".join(filter(str.isdigit, line.split(":")[1])))
                    break
        except:
            score = 5
        
        should_continue = score < 7 and iteration < max_iterations
        
        return {
            "iteration": iteration,
            "evaluation": evaluation,
            "_should_continue": should_continue
        }
    
    def _should_continue(self, state: AgentState) -> Literal["continue", "end"]:
        if state.get("_should_continue", False):
            return "continue"
        return "end"
    
    def run(self, query: str, max_iterations: int = 3) -> Dict:
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "search_results": "",
            "answer": "",
            "iteration": 0,
            "max_iterations": max_iterations
        }
        
        config = {"configurable": {"thread_id": "1"}}
        
        # Stream avec gestion d'erreurs
        final_state = None
        try:
            for output in self.agent.stream(initial_state, config=config):
                for node_name, node_output in output.items():
                    if "answer" in node_output:
                        print(f"\n--- {node_name} ---")
                        print(node_output.get("answer", ""))
            
            final_state = self.agent.get_state(config)
            
        except Exception as e:
            print(f"⚠️  Erreur pendant l'exécution: {e}")
            # Fallback: récupérer le dernier état
            final_state = self.agent.get_state(config)
        
        return {
            "answer": final_state.values.get("answer", "") if final_state else "",
            "search_results": final_state.values.get("search_results", "") if final_state else "",
            "iterations": final_state.values.get("iteration", 0) if final_state else 0
        }
    
    def visualize_graph(self):
        try:
            from IPython.display import Image, display
            png_data = self.agent.get_graph().draw_mermaid_png()
            display(Image(png_data))
            return png_data
        except ImportError:
            print("Install IPython to visualize the graph.")
            return None
