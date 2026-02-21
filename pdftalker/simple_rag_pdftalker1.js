import 'dotenv/config';
import OpenAI from "openai";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf"
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { QdrantVectorStore } from "@langchain/qdrant";

const client = new OpenAI({
    apiKey: process.env.openai_apikey,
});

//pdf loader
const nike10kPdfPath = "./nodejs.pdf"
const loader = new PDFLoader(nike10kPdfPath)
const docs = await loader.load()

//chunking
const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 1000, chunkOverlap: 100 })
const texts = await splitter.splitDocuments(docs);


// embedding
const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-3-large",
  apiKey: process.env.openai_apikey,
});


// Store in Qdrant Cloud
/*
const vectorStore = await QdrantVectorStore.fromDocuments(
  texts,
  embeddings,
  {
    url: process.env.qdrant_url,
    apiKey: process.env.qdrant_apikey,
    collectionName: "nodejs_docs", // your collection name
  }
);
*/

// Just connects to existing collection - no upload
const vectorStore = new QdrantVectorStore(embeddings, {
  url: process.env.qdrant_url,
  apiKey: process.env.qdrant_apikey,
  collectionName: "nodejs_docs",
});



// 2. Your question
const question = "differnce between callback function and callback chaining";
const results = await vectorStore.similaritySearch(question, 4);
//console.log(typeof results)

// 1. Extract context from results
const context = results.map((docs, i) => 
  `Source ${i + 1} (Page ${docs.metadata.loc?.pageNumber || 'N/A'}):\n${docs.pageContent}`
).join('\n\n---\n\n');
//console.log(typeof context);

// system prompt
const convomessages = [{
  role: "system",
  content:"Answer based only on the provided context. If the answer isn't in the context, say 'I don't have enough information."
}];

// 3. Create message with context
convomessages.push({
    role :"user",
    content: `Context from documents: ${context} Based on the above context, answer this question: ${question}`
})

// 4. Send to ChatGPT

const response= await client.chat.completions.create({
    model: "gpt-5-mini",
    messages: convomessages,
});



// 5. Print answer
console.log("\n=== ANSWER ===");
console.log(response.choices[0].message.content);

//Show which pages were used

console.log("\n=== SOURCES ===");
results.forEach(docs => {
  console.log(`- Page ${docs.metadata.loc?.pageNumber}: ${docs.pageContent.substring(0, 100)}...`);
});


// "relationship between callback function and callback chaining"; -- first model