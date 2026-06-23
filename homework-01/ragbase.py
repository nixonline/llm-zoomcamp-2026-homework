import json


INSTRUCTIONS = '''
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
'''

PROMPT_TEMPLATE = '''
QUESTION: {question}

CONTEXT:
{context}
'''.strip()

AGENT_INSTRUCTIONS = '''
You're a course teaching assistant. Answer the student's question using the search tool.
Make multiple searches with different keywords before answering.
'''.strip()


class RAGBase:

    def __init__(
        self,
        index,
        llm_client,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model='gpt-5.4-mini'
    ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model

    def search(self, query: str, num_results: int = 5) -> list[dict[str, str]]:
        """Search the course materials for chunks matching the given query."""
        boost_dict = {"content": 2.0, "filename": 0.5}
        filter_dict = {}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append('Filename: ' + doc['filename'])
            lines.append('Content: ' + doc['content'])

        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm(self, prompt, show_usage=False):
        input_messages = [
            {'role': 'developer', 'content': self.instructions},
            {'role': 'user', 'content': prompt}
        ]

        response = self.llm_client.responses.create(
            model=self.model,
            input=input_messages
        )

        if show_usage:
            print("Usage:", response.usage)

        return response.output_text

    def rag(self, query, show_usage=False):
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        answer = self.llm(prompt, show_usage=show_usage)
        return answer

    def agentic_rag(
        self,
        query: str,
        instructions: str = AGENT_INSTRUCTIONS,
        max_iterations: int = 10,
    ) -> tuple[str, int]:
        """Answer a question with an LLM-controlled search loop.

        Returns the final answer and the number of times the model called search.
        """
        search_tool = {
            "type": "function",
            "name": "search",
            "description": self.search.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords to search for in the course materials.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        }

        messages = [
            {"role": "developer", "content": instructions},
            {"role": "user", "content": query},
        ]
        search_call_count = 0

        for iteration in range(1, max_iterations + 1):
            print(f"iteration #{iteration}...")
            response = self.llm_client.responses.create(
                model=self.model,
                input=messages,
                tools=[search_tool],
            )
            messages.extend(response.output)

            function_calls = [
                item for item in response.output
                if item.type == "function_call"
            ]

            if not function_calls:
                return response.output_text, search_call_count

            for call in function_calls:
                if call.name != "search":
                    raise ValueError(f"Unknown tool requested: {call.name}")

                arguments = json.loads(call.arguments)
                print(f"search #{search_call_count + 1}: {arguments['query']}")
                results = self.search(**arguments)
                search_call_count += 1
                messages.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(results),
                })

        raise RuntimeError(
            f"Agent did not finish within {max_iterations} iterations"
        )
