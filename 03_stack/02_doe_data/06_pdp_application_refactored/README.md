#### PROD (with local docker registry)

# Docker Login 
docker login 10.10.71.6:8080 --username $DOCKER_USERNAME --password $DOCKER_PASSWORD

# Backend Image builden and taggen
docker build -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .

# with no cache
docker build --no-cache -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .

# push Backend Image in lokale Registry 
docker push 10.10.71.6:8080/pdp_plotter_backend:latest

# Frontend Image builden with tag
docker build -t 10.10.71.6:8080/pdp_plotter_frontend:latest ./pdp_plotter_frontend


# push Frontend Image in lokale Registry 
docker push 10.10.71.6:8080/pdp_plotter_frontend:latest

# on vm: 
docker compose up -d



####  Abbreviation, e.g. if only new models have been added
docker build -f 02_doe_data/06_pdp_application_refactored/backend/Dockerfile -t 10.10.71.6:8080/pdp_plotter_backend:latest .   ##--> ohne no cache

docker pull 10.10.71.6:8080/pdp_plotter_backend:latest

docker compose up -d