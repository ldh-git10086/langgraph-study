import "dotenv/config";
import {
  StateGraph,
  StateSchema,
  MessagesValue,
  ReducedValue,
  type GraphNode,
  type ConditionalEdgeRouter,
  START,
  END,
} from "@langchain/langgraph";
import { ChatAlibabaTongyi } from "@langchain/community/chat_models/alibaba_tongyi";
import { tool } from "@langchain/core/tools";
import { SystemMessage } from "@langchain/core/messages";
import { AIMessage, ToolMessage } from "@langchain/core/messages";
import { z } from "zod/v4";
//import { z } from "zod/v4";
const model = new ChatAlibabaTongyi({
  model: "qwen-turbo", // 千问免费模型
  temperature: 0,
});
const add = tool(({ a, b }) => a + b, {
  name: "add",
  description: "Add two numbers",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("Second number"),
  }),
});

const multiply = tool(({ a, b }) => a * b, {
  name: "multiply",
  description: "Multiply two numbers",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("Second number"),
  }),
});

const divide = tool(({ a, b }) => a / b, {
  name: "divide",
  description: "Divide two numbers",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("Second number"),
  }),
});
// Augment the LLM with tools
const toolsByName = {
  [add.name]: add,
  [multiply.name]: multiply,
  [divide.name]: divide,
};
const tools = Object.values(toolsByName);
const modelWithTools = model.bindTools(tools);

const MessagesState = new StateSchema({
  messages: MessagesValue,
  llmCalls: new ReducedValue(
    z.number().default(0),
    { reducer: (x, y) => x + y }
  ),
});

//定义模型节点
const llmCall: GraphNode<typeof MessagesState> = async (state) => {
  const response = await modelWithTools.invoke([
    new SystemMessage(
      "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
    ),
    ...state.messages,
  ]);
  return {
    messages: [response],
    llmCalls: 1,
  };
};
//定义工具节点
const toolNode: GraphNode<typeof MessagesState> = async (state) => {
  const lastMessage = state.messages.at(-1);

  if (lastMessage == null || !AIMessage.isInstance(lastMessage)) {
    return { messages: [] };
  }

  const result: ToolMessage[] = [];
  for (const toolCall of lastMessage.tool_calls ?? []) {
    const tool = toolsByName[toolCall.name as keyof typeof toolsByName];
    if (!tool) continue;
    const output = await tool.invoke(toolCall);
    result.push(new ToolMessage({
      tool_call_id: toolCall.id!,
      content: String(output),
    }));
  }

  return { messages: result };
};

//定义结束约束
const shouldContinue: ConditionalEdgeRouter<typeof MessagesState, "toolNode"> = (state) => {
  const lastMessage = state.messages.at(-1);

  // Check if it's an AIMessage before accessing tool_calls
  if (!lastMessage || !AIMessage.isInstance(lastMessage)) {
    return END;
  }

  // If the LLM makes a tool call, then perform an action
  if (lastMessage.tool_calls?.length) {
    return "toolNode";
  }

  // Otherwise, we stop (reply to the user)
  return END;
};

const agent = new StateGraph(MessagesState)
  .addNode("llmCall", llmCall)
  .addNode("toolNode", toolNode)
  .addEdge(START, "llmCall")
  .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
  .addEdge("toolNode", "llmCall")
  .compile();

// Invoke
import { HumanMessage } from "@langchain/core/messages";
const result = await agent.invoke({
  messages: [new HumanMessage("Add 3 and 4.")],
});

for (const message of result.messages) {
  console.log(`[${message.type}]: ${message.text}`);
  console.log(message)
}
// [
//   HumanMessage {
//     "id": "e9bc4c50-c167-47ea-8178-3dfe5b1bb136",
//     "content": "Add 3 and 4.",
//     "additional_kwargs": {},
//     "response_metadata": {}
//   },
//   AIMessage {
//     "id": "d5cf456b-3af0-4506-b964-ac7d2e803d0d",
//     "content": "",
//     "additional_kwargs": {
//       "tool_calls": [
//         {
//           "id": "call_7abbe920d39c406ca3afbe",
//           "type": "function",
//           "function": "[Object]",
//           "index": 0
//         }
//       ]
//     },
//     "response_metadata": {
//       "tokenUsage": {
//         "promptTokens": 435,
//         "completionTokens": 24,
//         "totalTokens": 459
//       },
//       "finish_reason": "tool_calls",
//       "model_provider": "alibaba_tongyi",
//       "model": "qwen-turbo",
//       "request_id": "3b4753c7-ca76-9556-ab8c-86ea0547ca9b"
//     },
//     "tool_calls": [
//       {
//         "name": "add",
//         "args": {
//           "a": 3,
//           "b": 4
//         },
//         "type": "tool_call",
//         "id": "call_7abbe920d39c406ca3afbe"
//       }
//     ],
//     "invalid_tool_calls": [],
//     "usage_metadata": {
//       "input_tokens": 435,
//       "output_tokens": 24,
//       "total_tokens": 459
//     }
//   },
//   ToolMessage {
//     "id": "24bb8ce2-f777-43b1-afda-e544f1ac38f7",
//     "content": "[object ToolMessage]",
//     "additional_kwargs": {},
//     "response_metadata": {},
//     "tool_call_id": "call_7abbe920d39c406ca3afbe"
//   },
//   AIMessage {
//     "id": "846ddff9-8de9-4ba8-833a-afbea59bdbc1",
//     "content": "The result of adding 3 and 4 is 7.",
//     "additional_kwargs": {},
//     "response_metadata": {
//       "tokenUsage": {
//         "promptTokens": 477,
//         "completionTokens": 13,
//         "totalTokens": 490
//       },
//       "finish_reason": "stop",
//       "model_provider": "alibaba_tongyi",
//       "model": "qwen-turbo",
//       "request_id": "6ff7cb0a-7e90-9b6f-8738-421e13f71929"
//     },
//     "tool_calls": [],
//     "invalid_tool_calls": [],
//     "usage_metadata": {
//       "input_tokens": 477,
//       "output_tokens": 13,
//       "total_tokens": 490
//     }
//   }
// ]