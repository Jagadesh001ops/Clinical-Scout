# Packages are installed before the code is copied, so a code change reuses them.
# They are downloaded again only when package.json or package-lock.json changes.
FROM node:24-alpine AS packages
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

FROM packages AS tests
COPY . .
CMD ["npm", "test"]

FROM packages AS build
COPY . .
RUN npm run build

# The finished website is plain files, so the final image has no Node.js and no packages.
FROM nginxinc/nginx-unprivileged:stable-alpine AS website
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
