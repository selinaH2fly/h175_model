#### PROD (with local docker registry)

# Docker Login 
docker login 10.10.71.6:8080 --username $DOCKER_USERNAME --password $DOCKER_PASSWORD

# Backend Image builden
docker build -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .

# tag Backend Image for lokale Registry
# docker tag pdp_plotter_backend 10.10.71.6:8080/pdp_plotter_backend:latest

docker build --no-cache -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .

# push Backend Image in lokale Registry 
docker push 10.10.71.6:8080/pdp_plotter_backend:latest

# Frontend Image builden (direkt mit Registry-Tag)
docker build -t 10.10.71.6:8080/pdp_plotter_frontend:latest ./pdp_plotter_frontend

# tag Frontend Image for lokale Registry (nicht mehr nötig)
# docker tag pdp_plotter_frontend 10.10.71.6:8080/pdp_plotter_frontend:latest

# push Frontend Image in lokale Registry 
docker push 10.10.71.6:8080/pdp_plotter_frontend:latest

# on vm: 
docker compose -f docker-compose_prod.yml up -d


### local Docker files 
docker compose -f docker-compose_local.yml up -d


#### abkürzung
docker build -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .   ##--> ohne no cache

docker pull 10.10.71.6:8080/pdp_plotter_backend:latest

docker compose up -d