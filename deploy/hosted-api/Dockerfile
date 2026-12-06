FROM node:24-bookworm-slim
ENV NODE_ENV=production PORT=8080
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts && npm cache clean --force
COPY server.cjs optimize.cjs telemetry.cjs smoke.cjs release-check.cjs ./
USER node
EXPOSE 8080
CMD ["node", "server.cjs"]
