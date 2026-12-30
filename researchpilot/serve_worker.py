"""Listen on a dual-stack socket (Railway health probes and private IPv6)."""
import os
import socket
import uvicorn
from .model_worker import create_worker

def main():
    with socket.socket(socket.AF_INET6,socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.setsockopt(socket.IPPROTO_IPV6,socket.IPV6_V6ONLY,0)
        sock.bind(("::",int(os.getenv("PORT","8000"))))
        sock.listen(128)
        uvicorn.Server(uvicorn.Config(create_worker(),workers=1)).run(sockets=[sock])

if __name__=="__main__":main()
