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
const create_new_query = await client.chat.completions.create({
    model: "gpt-5-mini",
    messages: [
        {role:"system",content:`
            you are helpful ai assistant who understand a user query and on the basis of what user want
            create a related 3 user query.
            RULES
            - output in strictly json format
            EXAMPLE
            user_query = explain me javascript callback function
            {user_query1 :"How do callback functions work in JavaScript with examples?"}
            {user_query2:"What is the difference between callbacks, promises, and async/await in JavaScript?"}
            {user_query3: "Why are callback functions important in asynchronous JavaScript?"}

        `},
        {
            role:"user", content :question
        }
    ]
});
//console.log(create_new_query.choices[0].message.content);

const queries = JSON.parse(create_new_query.choices[0].message.content);

console.log(queries);

async function semantic_searching(queries) {
    const [results1, results2, results3] = await Promise.all([
        vectorStore.similaritySearch(queries.user_query1, 3),
        vectorStore.similaritySearch(queries.user_query2, 3),
        vectorStore.similaritySearch(queries.user_query3, 3)
    ]);
    
    const seenIds = new Set();
    const uniqueResults = [];
    
    for (const doc of [...results1, ...results2, ...results3]) {
        if (!seenIds.has(doc.id)) {
            seenIds.add(doc.id);
            uniqueResults.push(doc);
        }
    }
    
    const context = uniqueResults.map((doc, i) => 
        `Source ${i + 1} (Page ${doc.metadata.loc?.pageNumber || 'N/A'}):\n${doc.pageContent}`
    ).join('\n\n---\n\n');
    
    return context;
}
const context = await semantic_searching(queries);
//console.log(context);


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

