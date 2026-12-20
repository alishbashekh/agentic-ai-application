CREATE TABLE agent_history (
  id SERIAL PRIMARY KEY,
  user_prompt TEXT NOT NULL,
  tool_used VARCHAR(100),
  tool_result TEXT,
  final_answer TEXT,
  created_at TIMESTAMP DEFAULT NOW()
);
