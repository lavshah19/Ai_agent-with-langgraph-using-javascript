import "dotenv/config";
import readline from "readline/promises";
import { stdin as input, stdout as output } from "process";
import { TavilySearch } from "@langchain/tavily";
import { MemorySaver } from "@langchain/langgraph";
import {
  MessagesAnnotation,
  StateGraph,
  START,
  END,
} from "@langchain/langgraph";

import { ChatGroq } from "@langchain/groq";
import { ToolNode } from "@langchain/langgraph/prebuilt";


const tool = new TavilySearch({
  maxResults: 3,
  topic: "general",
  // includeAnswer: false,
  // includeRawContent: false,
  // includeImages: false,
  // includeImageDescriptions: false,
  // searchDepth: "basic",
  // timeRange: "day",
  // includeDomains: [],
  // excludeDomains: [],
  apiKey:process.env.TAVILY_API_KEY,
});

const checkpointer = new MemorySaver();
const tools = [tool];
const toolNode = new ToolNode(tools);
const langGraphConfig = {
  configurable: {
    thread_id: "test-thread",
  },
};

const model = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  apiKey: process.env.GROQ_API_KEY,
}).bindTools(tools);

async function mockLlm(state) {
  // here we will call the llm model here with the state
  // console.log("groq llm is calling ........");
  // console.log("state in mockllm ", state);
  const responseFromLLM = await model.invoke(state.messages);

  return { messages: [responseFromLLM] };
}
// mockLlm({ messages: [{ role: "user", content: "test" }] });


function shouldUseTool(state){

  const lastMessage = state.messages[state.messages.length -1];
if(lastMessage.tool_calls.length >0){
  // console.log("inside tool tool:",state)
  return "tool_node";
}

// console.log("inside tool end:",state)
  return END;

}

const graph = new StateGraph(MessagesAnnotation)
  .addNode("mock_llm", mockLlm)
  .addNode("tool_node", toolNode)
  .addEdge(START, "mock_llm")
  .addEdge("tool_node", "mock_llm")
  .addConditionalEdges("mock_llm",shouldUseTool)
  .compile({checkpointer});

async function main() {
  // Create readline interface with promise support
  const rl = readline.createInterface({ input, output });

  // Ask questions using await
  while (true) {
    const userPrompt = await rl.question(
      "What is your command? (type '/exit' to quit) "
    );
    if (userPrompt.toLowerCase() === "/exit") {
      console.log("Exiting...");
      break;
    }
    const lastState = await graph.invoke({
      messages: [{ role: "user", content: userPrompt }],
    },langGraphConfig);
    // console.log(`You entered: ${userPrompt}`);
    // console.log(lastState,"lastState..........")
    console.log("AI:", lastState.messages[lastState.messages.length - 1].content);
  }

  // Close interface
  rl.close();
}

// Run the async function
main();

/*
1.define node function 
2. build the graph
3. compileand invoke the graph
*/
