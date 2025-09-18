# --- Build Stage ---
FROM node:20 AS builder
WORKDIR /app

# Copy package files first for better caching
COPY package*.json ./
RUN npm install

# Copy source code
COPY . .

# Build the Angular app
RUN chmod +x node_modules/.bin/ng
RUN npx ng build --configuration production 



# --- Production Stage ---
FROM nginx:alpine

# Copy built Angular app
COPY --from=builder /app/dist/pdp_plotter_frontend/browser/ /usr/share/nginx/html/

# Copy custom nginx configuration
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Verify files are copied
RUN ls -la /usr/share/nginx/html/

# Expose port
EXPOSE 80

# Start nginx
CMD ["nginx", "-g", "daemon off;"]
