from langchain.tools import tool
from dotenv import load_dotenv
load_dotenv()
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os


tavily=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query:str)->str:
    """Search the web for recent and reliable information on a topic.Return titles,URLs and Snippets"""
    results=tavily.search(query=query,max_results=5)

    out=[]

    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURL:{r['url']}\nSnippet:{r['content'][:300]}\n"
        )
    return "\n----\n".join(out)


@tool
def web_scraper(url:str)->str:
    """Scrape the content of a webpage and return the text"""
    try:
        response=requests.get(url)
        soup=BeautifulSoup(response.text,'html.parser')
        for tag in soup(["script","style"]):
            tag.decompose()
        return soup.get_text()
    except Exception as e:
        return f"Error occurred while scraping the webpage: {str(e)}"  
