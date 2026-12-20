FROM node:22-alpine

WORKDIR /app
COPY package.json ./
COPY src ./src
COPY test ./test
COPY web ./web

CMD ["node", "src/lichess-bot.js", "--matchmake"]
