## 代码详解

- 1 创建大模型实例
const model = new ChatAlibabaTongyi({
  model: "qwen-turbo", // 千问免费模型
  temperature: 0,//代表完全确定性
});
需要在.env中配置ALIBABA_API_KEY

- 2创建工具实例
const add = tool(({ a, b }) => a + b//工具函数,
{
  name: "add",//工具名称
  description: "Add two numbers",//工具描述
  schema: z.object({//参数校验+参数描述，参数描述会告诉大模型
    a: z.number().describe("First number"),
    b: z.number().describe("Second number"),
  }),
});
- 3创建工具映射字典，把具体工具告诉大模型
const toolsByName = {
  [add.name]: add,
  [multiply.name]: multiply,
  [divide.name]: divide,
};//工具映射
const tools = Object.values(toolsByName);//提取value组成数组
const modelWithTools = model.bindTools(tools);//告知大模型
- 4创建工作流全局状态
const MessagesState = new StateSchema({
  messages: MessagesValue,//上下文
  llmCalls: new ReducedValue(//用来统计大模型调用次数
    z.number().default(0),
    { reducer: (x, y) => x + y }
  ),
});
- 5 定义大模型调用的节点
const llmCall: GraphNode<typeof MessagesState> = async (state) => {
  const response = await modelWithTools.invoke([
    new SystemMessage(
      "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
    ),
    ...state.messages,
  ]);//将系统提示词和上下文注入大模型，返回aimessage
  return {
    messages: [response],
    llmCalls: 1,
  };//return 直接在state.messages中追加内容
};
- 6 定义工具节点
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
思路就是 取出上下文中最后一条，判断是不是aimessage ，如果不是就不添加内容，如果不是就从最后一条消息的tool_call中，取出工具名，映射为真正的工具，再将toolcall invoke到工具里产生返回结果，返回结果以ToolMessage形式存放到上下文中，注意字段

- 7定义结束约束 也就是分支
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
如果最后一条上下文不是ai的就跳转end
如果是就判断存不存在工具，存在工具就跳转工具节点调用工具，不存在就跳转end

- 8最后创建图，再编译，注意用户提示词，agent就流转起来了
 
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